"""Модуль восприятия - распознавание лиц с оптимизацией"""
import cv2
from deepface import DeepFace
import numpy as np
import time
import os
import sys
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'AI'))

HAS_CUSTOM_NN = False

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
logging.getLogger('tensorflow').setLevel(logging.ERROR)

class PerceptionAgent:
    def __init__(self, config, employees_db):
        self.config = config
        self.employees_db = employees_db
        self.last_recognition = {}
        self.confidence_history = deque(maxlen=10)
        self.executor = ThreadPoolExecutor(max_workers=config.MAX_WORKERS)
        self.lock = threading.Lock()
        
        self.recognition_cache = {}
        self.cache_timeout = 2

        try:
            from metrics import SecurityMetrics
            self.metrics = SecurityMetrics()
        except ImportError:
            self.metrics = None

        self.custom_nn = None

        print("👁️ Perception Agent инициализирован")
        print("⚠️ Custom NN not available")

        print("\n" + "="*60)
        print("📋 ЗАГРУЖЕННАЯ БАЗА СОТРУДНИКОВ:")
        print("="*60)
        if employees_db:
            for filename, data in employees_db.items():
                emb_size = len(data.get('embedding', []))
                print(f"   ✅ {data['name']} (embedding: {emb_size})")
        else:
            print("   ❌ БАЗА ПУСТАЯ!")
        print("="*60 + "\n")

    def recognize_with_cache(self, frame, cam_id):
        """Распознавание с кэшированием"""
        now = time.time()
        cache_key = f"{cam_id}_{now // self.cache_timeout}"
        
        if cache_key in self.recognition_cache:
            cached_time, cached_result = self.recognition_cache[cache_key]
            if now - cached_time < self.cache_timeout:
                return cached_result
        
        result = self._recognize_person(frame, cam_id)
        
        with self.lock:
            self.recognition_cache[cache_key] = (now, result)
            self.recognition_cache = {
                k: v for k, v in self.recognition_cache.items()
                if now - v[0] < self.cache_timeout
            }
        
        return result

    def _recognize_person(self, frame, cam_id):
        """Распознавание с ПРОВЕРКОЙ наличия лица"""
        print(f"\n🔍 [{cam_id}] Начинаю распознавание...")
        
        if frame is None or frame.size == 0 or len(frame.shape) < 2:
            print("   ⚠️ Пустой или невалидный кадр")
            return None, 0, [], False
        
        try:
            faces = DeepFace.extract_faces(
                img_path=frame,
                detector_backend='mtcnn',
                enforce_detection=True,
                align=True
            )
            
            if not faces or len(faces) == 0:
                print("   ⚠️ Лицо НЕ обнаружено")
                return None, 0, [], False
            
            print(f"   ✅ Лицо обнаружено ({len(faces)} шт.)")
            
        except Exception as e:
            print(f"   ⚠️ Лицо НЕ найдено: {str(e)[:50]}")
            return None, 0, [], False
        
        person_name = None
        confidence = 0
        all_confidences = []
        face_detected = True
        
        try:
            print("   🔍 Пробую DeepFace...")
            
            result = DeepFace.represent(
                img_path=frame,
                model_name='Facenet',
                detector_backend='mtcnn',
                enforce_detection=False,
                align=True
            )
            
            if result and len(result) > 0:
                print("   ✅ DeepFace вернул результат")
                
                embedding = result[0]['embedding']
                df_confidences = []
                
                for _, data in self.employees_db.items():
                    db_emb = np.array(data['embedding'])
                    curr_emb = np.array(embedding)
                    conf = float(np.dot(db_emb, curr_emb) / (
                        np.linalg.norm(db_emb) * np.linalg.norm(curr_emb)
                    ))
                    df_confidences.append((data['name'], conf))
                
                df_confidences.sort(key=lambda x: x[1], reverse=True)
                
                print("   📊 ВСЕ результаты:")
                for name, conf in df_confidences:
                    marker = " ← ТЫ" if name == "per2" else ""
                    print(f"      {name}: {conf*100:.1f}%{marker}")
                
                if df_confidences:
                    best_name, best_conf = df_confidences[0]
                    print(f"   🎯 Лучший: {best_name} ({best_conf*100:.1f}%)")
                    
                    if len(df_confidences) >= 2:
                        gap = best_conf - df_confidences[1][1]
                        if gap < self.config.CONFIDENCE_GAP:
                            print(f"   ⚠️ Разница слишком мала: {gap*100:.1f}%")
                            best_name = None
                            best_conf = 0
                    
                    if best_name and best_conf >= self.config.MIN_CONFIDENCE:
                        person_name = best_name
                        confidence = best_conf
                        all_confidences = df_confidences
                        print(f"   ✅ ПРИНЯЛ: {person_name} ({confidence*100:.1f}%)")
                    else:
                        if best_name:
                            print(f"   ⚠️ Уверенность {best_conf*100:.1f}% < {self.config.MIN_CONFIDENCE*100:.0f}%")
                    
                    if self.metrics:
                        for name, conf in df_confidences:
                            if person_name and name == person_name:
                                self.metrics.add_genuine_score(conf)
                            else:
                                self.metrics.add_imposter_score(conf)
        
        except Exception as e:
            print(f"   ❌ DeepFace ошибка: {e}")
        
        if person_name:
            self.confidence_history.append({
                'person': person_name,
                'confidence': confidence
            })
        
        return person_name, confidence, all_confidences, face_detected

    def get_recognition_stats(self):
        """Статистика распознаваний"""
        if not self.confidence_history:
            return {}
        
        stats = {}
        for record in list(self.confidence_history)[-20:]:
            person = record['person']
            if person not in stats:
                stats[person] = {'count': 0, 'confidences': []}
            stats[person]['count'] += 1
            stats[person]['confidences'].append(record['confidence'])
        
        for person in stats:
            confs = stats[person]['confidences']
            stats[person]['avg_confidence'] = sum(confs) / len(confs) if confs else 0
        
        return stats

    def shutdown(self):
        self.executor.shutdown(wait=False)
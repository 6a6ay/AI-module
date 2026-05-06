"""Модуль обнаружения НЕИЗВЕСТНЫХ лиц"""

import time
import threading
from datetime import datetime

class UnknownDetector:
    """Детектор незнакомцев - обнаруживает лиц не из базы"""
    
    def __init__(self, config):
        self.config = config
        self.unknown_faces = {}  # {room_id: {'first_seen': time, 'count': int}}
        self.lock = threading.Lock()
        self.alert_cooldown = {}  # {room_id: last_alert_time}
        self.unknown_timeout = 3.0  # Ждём 3 секунды перед тревогой
        self.min_frames = 5  # Минимум 5 кадров с неизвестным
        
        print("🔍 Unknown Detector инициализирован")
    
    def check_frame(self, room_id, person_name, confidence, face_detected):
        """
        Проверка кадра на наличие незнакомца
        
        Args:
            room_id: комната
            person_name: распознанное имя (или None)
            confidence: уверенность
            face_detected: обнаружено ли лицо
        
        Returns:
            bool: True если нужно тревожить (НЕИЗВЕСТНЫЙ!)
        """
        
        # Если лицо НЕ обнаружено - сбрасываем счётчик
        if not face_detected:
            with self.lock:
                if room_id in self.unknown_faces:
                    del self.unknown_faces[room_id]
            return False
        
        # Лицо ЕСТЬ
        with self.lock:
            now = time.time()
            
            # Если человек распознан - сбрасываем
            if person_name is not None and confidence >= 0.50:
                if room_id in self.unknown_faces:
                    print(f"   ✅ {room_id}: {person_name} распознан, сброс счётчика")
                    del self.unknown_faces[room_id]
                return False
            
            # Лицо есть, но НЕ распознали
            if room_id not in self.unknown_faces:
                # Первое обнаружение
                self.unknown_faces[room_id] = {
                    'first_seen': now,
                    'count': 1,
                    'last_seen': now
                }
                print(f"   ⚠️  {room_id}: Лицо обнаружено, начинаю отслеживание...")
                return False
            
            # Обновляем счётчик
            unknown_data = self.unknown_faces[room_id]
            unknown_data['count'] += 1
            unknown_data['last_seen'] = now
            
            elapsed_time = now - unknown_data['first_seen']
            
            # Проверяем условия для тревоги:
            # 1. Прошло 3+ секунды
            # 2. Минимум 5 кадров
            # 3. Не в cooldown
            
            if elapsed_time >= self.unknown_timeout and unknown_data['count'] >= self.min_frames:
                # Проверяем cooldown (не тревожить чаще чем раз в 30 сек)
                if room_id in self.alert_cooldown:
                    if now - self.alert_cooldown[room_id] < 30:
                        return False
                
                # 🔴 ТРЕВОГА!
                self.alert_cooldown[room_id] = now
                print(f"   🚨 {room_id}: НЕИЗВЕСТНЫЙ (время: {elapsed_time:.1f}с, кадров: {unknown_data['count']})")
                return True
            
            # Ещё ждём
            if elapsed_time < self.unknown_timeout:
                print(f"   ⏳ {room_id}: Распознавание... ({elapsed_time:.1f}с, кадров: {unknown_data['count']})")
            
            return False
    
    def clear_room(self, room_id):
        """Очистка комнаты (человек вышел)"""
        with self.lock:
            if room_id in self.unknown_faces:
                print(f"   🧹 {room_id}: очистка детектора")
                del self.unknown_faces[room_id]
    
    def get_status(self):
        """Получить статус детектора"""
        with self.lock:
            status = {}
            for room_id, data in self.unknown_faces.items():
                status[room_id] = {
                    'unknown_detected': True,
                    'time_elapsed': time.time() - data['first_seen'],
                    'frame_count': data['count']
                }
            return status
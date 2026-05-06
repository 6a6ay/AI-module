"""Модуль обучения - адаптация и улучшение"""

import time
import numpy as np
from collections import defaultdict
import threading

class LearningAgent:
    def __init__(self, config, perception_agent, memory_agent):
        self.config = config
        self.perception = perception_agent
        self.memory = memory_agent
        self.person_confidence_stats = defaultdict(list)
        self.adaptive_thresholds = {}
        self.learning_sessions = 0
        self.lock = threading.Lock()
        
        print("📚 Learning Agent инициализирован")
    
    def observe_and_learn(self, person_name, confidence, room_id):
        """Наблюдение и обучение"""
        if person_name is None:
            return
        
        with self.lock:
            # Сохраняем статистику уверенности
            self.person_confidence_stats[person_name].append({
                'confidence': confidence,
                'room_id': room_id,
                'time': time.time()
            })
            
            # Оставляем последние 50 наблюдений
            if len(self.person_confidence_stats[person_name]) > 50:
                self.person_confidence_stats[person_name] = \
                    self.person_confidence_stats[person_name][-50:]
    
    def adapt_thresholds(self):
        """Адаптация порогов для каждого человека"""
        if not self.config.ADAPTIVE_THRESHOLD:
            return
        
        with self.lock:
            for person, observations in self.person_confidence_stats.items():
                if len(observations) >= self.config.MIN_SAMPLES_FOR_LEARNING:
                    confidences = [obs['confidence'] for obs in observations]
                    
                    # Считаем среднее и стандартное отклонение
                    avg_conf = np.mean(confidences)
                    std_conf = np.std(confidences)
                    
                    # Адаптируем порог
                    # Если человек стабильно распознаётся с высокой уверенностью — можно повысить порог
                    # Если низкая — понизить
                    adaptive_threshold = max(0.30, min(0.50, avg_conf - std_conf))
                    
                    self.adaptive_thresholds[person] = {
                        'threshold': adaptive_threshold,
                        'avg_confidence': avg_conf,
                        'std_confidence': std_conf,
                        'samples': len(observations)
                    }
                    
                    print(f"   📚 {person}: порог={adaptive_threshold:.2f}, "
                          f"среднее={avg_conf:.2f}, отклонение={std_conf:.2f}")
    
    def get_personal_threshold(self, person_name):
        """Получить персональный порог для человека"""
        if person_name in self.adaptive_thresholds:
            return self.adaptive_thresholds[person_name]['threshold']
        return self.config.MIN_CONFIDENCE
    
    def get_learning_report(self):
        """Отчёт об обучении"""
        with self.lock:
            report = {
                'total_people': len(self.person_confidence_stats),
                'adaptive_thresholds': len(self.adaptive_thresholds),
                'learning_sessions': self.learning_sessions,
                'people_stats': {}
            }
            
            for person, threshold_info in self.adaptive_thresholds.items():
                report['people_stats'][person] = {
                    'threshold': threshold_info['threshold'],
                    'avg_confidence': threshold_info['avg_confidence'],
                    'samples': threshold_info['samples']
                }
            
            return report
    
    def start_learning_session(self):
        """Начать сессию обучения"""
        self.learning_sessions += 1
        print(f"   📚 Сессия обучения #{self.learning_sessions}")
        self.adapt_thresholds()
    
    def export_learned_data(self):
        """Экспорт обученных данных"""
        with self.lock:
            return {
                'adaptive_thresholds': self.adaptive_thresholds,
                'confidence_stats': {
                    person: [obs['confidence'] for obs in obs_list]
                    for person, obs_list in self.person_confidence_stats.items()
                }
            }
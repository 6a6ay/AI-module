"""Модуль памяти - хранение информации о наблюдениях"""

import time
import threading
from datetime import datetime  # ← Добавлено!
from collections import defaultdict

class MemoryAgent:
    """Агент памяти для хранения информации о наблюдениях"""
    
    def __init__(self, config):
        self.config = config
        self.memory = {}  # История по комнатам
        self.current_occupancy = {}  # ← Текущие occupants по комнатам!
        self.observation_history = []
        self.lock = threading.Lock()
        
        print("🧠 Memory Agent инициализирован")
    
    def add_observation(self, person_name, room_id, confidence, cam_id, is_unknown=False):
        """Добавление наблюдения"""
        with self.lock:
            now = time.time()
            
            # Обновляем текущее состояние комнаты
            self.current_occupancy[room_id] = {
                'person': person_name,
                'confidence': confidence,
                'cam_id': cam_id,
                'time': now,
                'datetime': datetime.fromtimestamp(now).strftime('%Y-%m-%d %H:%M:%S'),
                'has_access': self._check_access(person_name, room_id) if person_name else False,
                'is_unknown': is_unknown  # ← Чужой ли это?
            }
            
            # Инициализация комнаты если нужно
            if room_id not in self.memory:
                self.memory[room_id] = []
            
            # Добавление наблюдения
            observation = {
                'person': person_name,
                'confidence': confidence,
                'cam_id': cam_id,
                'timestamp': now,
                'datetime': datetime.fromtimestamp(now).strftime('%Y-%m-%d %H:%M:%S'),
                'is_unknown': is_unknown
            }
            
            self.memory[room_id].append(observation)
            self.observation_history.append(observation)
            
            # Очистка старых записей (храним последние 100)
            if len(self.memory[room_id]) > 100:
                self.memory[room_id] = self.memory[room_id][-100:]
            
            if len(self.observation_history) > 1000:
                self.observation_history = self.observation_history[-1000:]
    
    def _check_access(self, person_name, room_id):
        """Проверка доступа"""
        if not person_name:
            return False
        
        if not hasattr(self, 'config') or not self.config:
            return False
        
        allowed_rooms = self.config.ACCESS_RULES.get(person_name, [])
        return room_id in allowed_rooms
    
    def clear_room(self, room_id):
        """Очистка комнаты"""
        with self.lock:
            # Удаляем из текущих occupants
            if room_id in self.current_occupancy:
                old_person = self.current_occupancy[room_id].get('person')
                entry_time = self.current_occupancy[room_id].get('time')
                
                if entry_time:
                    duration = time.time() - entry_time
                    print(f"   📝 {old_person} ВЫШЕЛ из {room_id} (был {duration:.0f} сек.)")
                
                del self.current_occupancy[room_id]
            
            # Очищаем историю комнаты
            if room_id in self.memory:
                self.memory[room_id] = []
    
    def get_room_occupancy(self, room_id):
        """Получить текущего occupant комнаты"""
        with self.lock:
            return self.current_occupancy.get(room_id)
    
    def get_last_observation(self, room_id):
        """Последнее наблюдение для комнаты"""
        with self.lock:
            if room_id in self.memory and self.memory[room_id]:
                return self.memory[room_id][-1]
            return None
    
    def get_entry_log(self, last_n=10):
        """Получить журнал входов/выходов"""
        with self.lock:
            return self.observation_history[-last_n:]
    
    def get_memory_stats(self):
        """Статистика памяти"""
        with self.lock:
            stats = {
                'total_rooms': len(self.memory),
                'occupied_rooms': len(self.current_occupancy),
                'total_observations': len(self.observation_history)
            }
            
            # Детали по комнатам
            room_details = {}
            for room_id, observations in self.memory.items():
                if observations:
                    last_obs = observations[-1]
                    room_details[room_id] = {
                        'last_person': last_obs.get('person'),
                        'total_obs': len(observations),
                        'is_unknown': last_obs.get('is_unknown', False)
                    }
            
            stats['rooms'] = room_details
            return stats
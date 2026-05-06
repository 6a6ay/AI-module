"""Модуль принятия решений"""

from collections import defaultdict
import time
from datetime import datetime
from enum import Enum
import threading

class DecisionType(Enum):
    """Типы решений"""
    ALLOW = "allow"
    DENY = "deny"
    ALERT = "alert"
    LOG = "log"
    UPDATE_STATUS = "update_status"

class DecisionAgent:
    """Агент принятия решений о доступе"""
    
    def __init__(self, config, memory_agent=None):
        self.config = config
        self.memory = memory_agent
        self.decision_history = []
        self.lock = threading.Lock()
        
        print("🧠 Decision Agent инициализирован")
    
    def make_decision(self, person_name, room_id, confidence, all_confidences, 
                      face_detected=True, recognition_time=0):
        """
        Принятие решения с обнаружением НЕИЗВЕСТНЫХ
        
        Args:
            person_name: имя распознанного (или None)
            room_id: комната
            confidence: уверенность
            all_confidences: все вероятности
            face_detected: обнаружено ли лицо
            recognition_time: время с момента обнаружения (сек)
        """
        
        # Если лицо НЕ обнаружено - ничего не делаем
        if not face_detected:
            return {
                'type': DecisionType.LOG,
                'action': 'log',
                'message': f"Нет лиц в {room_id}",
                'is_unknown': False
            }
        
        # 🔴 Если лицо есть, но person_name = None (не распознали)
        if person_name is None:
            # Ждём 3 секунды перед тревогой!
            if recognition_time < 3.0:
                return {
                    'type': DecisionType.LOG,
                    'action': 'log',
                    'message': f"Распознавание... ({recognition_time:.1f}с)",
                    'is_unknown': False
                }
            else:
                # Прошло 3 секунды и так и не распознали
                return {
                    'type': DecisionType.ALERT,
                    'action': 'alert',
                    'message': f"🚨 НЕИЗВЕСТНЫЙ человек в {room_id} (не распознан)!",
                    'is_unknown': True
                }
        
        # ✅ Человек распознан - ПРОВЕРЯЕМ ЕСТЬ ЛИ ОН В ACCESS_RULES
        allowed_rooms = self.config.ACCESS_RULES.get(person_name, [])
        
        # 🔴 Если человека НЕТ в ACCESS_RULES → НЕИЗВЕСТНЫЙ!
        if not allowed_rooms:
            return {
                'type': DecisionType.ALERT,
                'action': 'alert',
                'message': f"🚨 НЕИЗВЕСТНЫЙ человек в {room_id} ({person_name} не в базе)!",
                'is_unknown': True
            }
        
        # ✅ Человек в базе - проверяем доступ в конкретную комнату
        has_access = room_id in allowed_rooms
        
        if has_access:
            return {
                'type': DecisionType.ALLOW,
                'action': 'allow',
                'message': f"✅ {person_name} в {room_id} (доступ есть)",
                'is_unknown': False
            }
        else:
            # 🔴 Распознан, в базе есть, но нет доступа в ЭТУ комнату
            return {
                'type': DecisionType.ALERT,
                'action': 'alert',
                'message': f"🚨 {person_name} в {room_id} (НЕТ ДОСТУПА)!",
                'is_unknown': False
            }
    
    def person_left(self, room_id):
        """Человек покинул комнату"""
        return {
            'type': DecisionType.UPDATE_STATUS,
            'action': 'update_status',
            'message': f"Комната {room_id} пуста",
            'is_unknown': False
        }
    
    def get_decision_stats(self):
        """Статистика решений"""
        with self.lock:
            from collections import defaultdict
            stats = defaultdict(int)
            for decision in self.decision_history[-50:]:
                stats[decision['type'].value] += 1
            return dict(stats)
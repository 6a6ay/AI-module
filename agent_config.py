"""Конфигурация ИИ-агента"""
class Config:
    """Класс конфигурации ИИ-агента"""
    # Распознавание
    MIN_CONFIDENCE = 0.50
    CONFIDENCE_GAP = 0.10
    RECOGNITION_TIMEOUT = 2

    # Память
    MEMORY_CAPACITY = 100
    FORGET_TIMEOUT = 300
    SHORT_TERM_MEMORY = 30

    # Обучение
    LEARNING_RATE = 0.1
    ADAPTIVE_THRESHOLD = True
    MIN_SAMPLES_FOR_LEARNING = 5

    # Решения
    DECISION_CONFIDENCE = 0.7
    ALERT_COOLDOWN = 30

    # Производительность
    FRAME_SKIP = 3
    ASYNC_PROCESSING = True
    MAX_WORKERS = 4

    # Камеры
    CAMERAS = {
        0: {'source': 0, 'room_id': 'room_2', 'name': 'Комната 2', 'priority': 1},
        1: {'source': 1, 'room_id': 'room_1', 'name': 'Комната 1', 'priority': 2},
    }

    # Правила доступа
    ACCESS_RULES = {
        'per1': ['room_1'],
        'per2': ['room_1'],
        'per3': ['room_1']
    }

    # ВРЕМЯ РАБОТЫ (24-часовой формат)
    DEFAULT_WORKING_HOURS = (9, 18)

    # Индивидуальное расписание
    PERSONAL_SCHEDULES = {
        'per2': (0, 4),
    }
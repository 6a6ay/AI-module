"""Координатор - управляет всеми агентами"""
import time
import threading
import cv2
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

class AgentCoordinator:
    def __init__(self, config, perception, memory, decision, learning, unknown_detector=None):
        self.config = config
        self.perception = perception
        self.memory = memory
        self.decision = decision
        self.learning = learning
        self.unknown_detector = unknown_detector
        self.executor = ThreadPoolExecutor(max_workers=config.MAX_WORKERS)
        self.running = False
        self.cameras = {}
        self.latest_frames = {}
        self._lock = threading.Lock()
        self.room_status = {}  # 🔥 ДОБАВЛЕНО: статус комнат для GUI
        print("🎮 Agent Coordinator инициализирован")

    def _video_capture_loop(self, cam_id, cam_config):
        """Непрерывный захват видео для GUI"""
        room_id = cam_config['room_id']
        cam_name = cam_config['name']
        source = cam_config['source']
        
        print(f"📹 {cam_name}: видеопоток запущен")
        
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"❌ {cam_name}: не удалось открыть камеру")
            return
        
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            while self.running:
                try:
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        with self._lock:
                            self.latest_frames[cam_id] = frame.copy()
                    else:
                        time.sleep(0.1)
                except Exception as e:
                    print(f"⚠️ {cam_name}: ошибка захвата: {e}")
                    time.sleep(0.5)
        finally:
            cap.release()
            print(f"🔴 {cam_name}: видеопоток остановлен")

    def start(self, cameras):
        """Запуск системы"""
        self.running = True
        self.cameras = cameras
        print("\n" + "="*60)
        print("🤖 ИИ-АГЕНТ ЗАПУЩЕН")
        print("="*60)
        
        threads = []
        
        for cam_id, cam_config in cameras.items():
            video_thread = threading.Thread(
                target=self._video_capture_loop,
                args=(cam_id, cam_config),
                daemon=True
            )
            video_thread.start()
            threads.append(video_thread)
            time.sleep(0.1)
        
        for cam_id, cam_config in cameras.items():
            process_thread = threading.Thread(
                target=self._process_camera,
                args=(cam_id, cam_config),
                daemon=True
            )
            process_thread.start()
            threads.append(process_thread)
        
        learning_thread = threading.Thread(
            target=self._learning_loop,
            daemon=True
        )
        learning_thread.start()
        
        return threads

    def _process_camera(self, cam_id, cam_config):
        """Обработка камеры для распознавания"""
        room_id = cam_config['room_id']
        cam_name = cam_config['name']
        print(f"🔍 {cam_name} ({room_id}): распознавание запущено")
        
        frame_count = 0
        last_person = None
        face_detected_time = None
        
        while self.running:
            try:
                with self._lock:
                    frame = self.latest_frames.get(cam_id)
                
                if frame is None or frame.size == 0 or len(frame.shape) < 2:
                    time.sleep(0.05)
                    continue
                
                frame_count += 1
                
                if frame_count % 100 == 0 and self.perception.metrics:
                    m = self.perception.metrics
                    print(f"\n📊 [{cam_name}] Накоплено: genuine={len(m.scores_genuine)}, imposter={len(m.scores_imposter)}")
                    eer, threshold = m.calculate_eer()
                    if eer is not None:
                        far, frr = m.calculate_far_frr_at_threshold(0.8)
                        print(f"   EER={eer:.3f}, FAR={far:.3f}, FRR={frr:.3f}")
                        try:
                            m.plot_roc_curve()
                        except Exception:
                            pass
                    else:
                        print("   ⚠️ Недостаточно данных для EER")
                
                if frame_count % self.config.FRAME_SKIP != 0:
                    time.sleep(0.05)
                    continue
                
                person_name = None
                confidence = 0
                all_confidences = []
                face_detected = False
                is_time_violation = False
                time_violation_msg = ""
                
                try:
                    result = self.perception.recognize_with_cache(frame.copy(), cam_id)
                    if len(result) == 4:
                        person_name, confidence, all_confidences, face_detected = result
                    else:
                        person_name, confidence, all_confidences = result
                        face_detected = (confidence > 0) or (person_name is not None)
                except Exception as e:
                    print(f"⚠️ {cam_name}: ошибка распознавания: {e}")
                    pass
                
                if face_detected:
                    if face_detected_time is None:
                        face_detected_time = time.time()
                        print(f"   ⏱️ {cam_name}: Лицо обнаружено...")
                    recognition_time = time.time() - face_detected_time
                else:
                    face_detected_time = None
                    recognition_time = 0
                
                # 🔥 ПРОВЕРКА ВРЕМЕНИ ДОСТУПА
                if person_name:
                    print(f"\n👤 {cam_name}: Распознан {person_name} ({confidence*100:.1f}%)")
                    face_detected_time = None
                    
                    current_hour = datetime.now().hour
                    schedule = self.config.PERSONAL_SCHEDULES.get(person_name, self.config.DEFAULT_WORKING_HOURS)
                    start_hour, end_hour = schedule
                    
                    is_time_violation = not (start_hour <= current_hour < end_hour)
                    if is_time_violation:
                        time_violation_msg = f"⚠️ Вне графика ({current_hour}:00)"
                        print(f"   🕐 АНОМАЛИЯ: {person_name} вошел в {current_hour}:00, должен быть {start_hour}:00-{end_hour}:00")
                
                # 🔥 ОБНОВЛЕНИЕ СТАТУСА ДЛЯ GUI (с информацией о времени!)
                with self._lock:
                    self.room_status[room_id] = {
                        'person': person_name,
                        'confidence': confidence,
                        'face_detected': face_detected,
                        'is_time_violation': is_time_violation,
                        'time_violation_msg': time_violation_msg,
                        'last_update': time.time()
                    }
                
                is_unknown_alert = False
                if self.unknown_detector:
                    try:
                        is_unknown_alert = self.unknown_detector.check_frame(
                            room_id=room_id,
                            person_name=person_name,
                            confidence=confidence,
                            face_detected=face_detected
                        )
                    except Exception as e:
                        print(f"⚠️ Unknown Detector error: {e}")
                
                if is_unknown_alert:
                    decision = {
                        'type': 'ALERT',
                        'action': 'alert',
                        'message': f"🚨 НЕИЗВЕСТНЫЙ в {room_id}!"
                    }
                    print(f"   🚨 {decision['message']}")
                else:
                    decision = self.decision.make_decision(
                        person_name, room_id, confidence, all_confidences,
                        face_detected=face_detected,
                        recognition_time=recognition_time
                    )
                    
                    # 🔥 ДОБАВЛЯЕМ информацию о нарушении времени к решению
                    if person_name and is_time_violation:
                        decision['message'] += f" | {time_violation_msg}"
                        decision['is_time_violation'] = True
                    
                    self._execute_decision(decision, room_id)
                
                if person_name:
                    self.learning.observe_and_learn(person_name, confidence, room_id)
                    allowed_rooms = self.config.ACCESS_RULES.get(person_name, [])
                    is_unknown_person = len(allowed_rooms) == 0
                    
                    self.memory.add_observation(
                        person_name, room_id, confidence, cam_id,
                        is_unknown=is_unknown_person
                    )
                    last_person = person_name
                    face_detected_time = None
                elif face_detected:
                    self.memory.add_observation(None, room_id, 0, cam_id, is_unknown=True)
                else:
                    if last_person:
                        self.memory.clear_room(room_id)
                        if self.unknown_detector:
                            try:
                                self.unknown_detector.clear_room(room_id)
                            except Exception:
                                pass
                        last_person = None
                        face_detected_time = None
                
                time.sleep(self.config.RECOGNITION_TIMEOUT)
                
            except KeyboardInterrupt:
                print(f"\n🔴 {cam_name}: остановлена")
                break
            except Exception as e:
                print(f"❌ {cam_name}: критическая ошибка: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(2)
                continue
        
        print(f"🔴 {cam_name} остановлена")

    def _execute_decision(self, decision, room_id):
        action = decision.get('action', '')
        message = decision.get('message', '')
        if action == 'alert':
            print(f"   🚨 {message}")

    def _learning_loop(self):
        while self.running:
            time.sleep(60)
            if self.running:
                try:
                    self.learning.start_learning_session()
                except Exception as e:
                    print(f"⚠️ Ошибка learning: {e}")

    def get_room_occupancy(self, room_id):
        if hasattr(self.memory, 'current_occupancy'):
            return self.memory.current_occupancy.get(room_id)
        return None

    def get_all_rooms_status(self):
        """🔥 ВОЗВРАЩАЕТ статус комнат С информацией о нарушении времени"""
        status = {}
        with self._lock:
            for cam_id, cam_config in self.cameras.items():
                room_id = cam_config['room_id']
                
                if room_id in self.room_status:
                    room_data = self.room_status[room_id]
                    person_name = room_data.get('person')
                    allowed_rooms = self.config.ACCESS_RULES.get(person_name, []) if person_name else []
                    has_access = room_id in allowed_rooms if person_name else None
                    
                    status[cam_id] = {
                        'room_id': room_id,
                        'person': person_name,
                        'has_access': has_access,
                        'confidence': room_data.get('confidence', 0),
                        'is_unknown': person_name is None and room_data.get('face_detected', False),
                        'is_time_violation': room_data.get('is_time_violation', False),
                        'time_violation_msg': room_data.get('time_violation_msg', '')
                    }
                else:
                    status[cam_id] = {
                        'room_id': room_id,
                        'person': None,
                        'has_access': None,
                        'confidence': 0,
                        'is_unknown': False,
                        'is_time_violation': False,
                        'time_violation_msg': ''
                    }
        
        return status

    def get_system_status(self):
        status = {
            'running': self.running,
            'memory': self.memory.get_memory_stats(),
            'learning': self.learning.get_learning_report(),
            'perception': self.perception.get_recognition_stats(),
            'rooms': self.get_all_rooms_status()
        }
        
        if self.unknown_detector:
            try:
                status['unknown_detector'] = self.unknown_detector.get_status()
            except Exception:
                status['unknown_detector'] = None
        
        return status

    def stop(self):
        print("\n⏳ Остановка...")
        self.running = False
        try:
            self.executor.shutdown(wait=False)
        except Exception:
            pass
        print("✅ Остановлено")
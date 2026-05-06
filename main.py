"""ИИ-Агент - система распознавания лиц и контроля доступа"""
import sys
import os
import time
import threading
import json
import cv2

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'AI'))

from agent_config import Config
from perception import PerceptionAgent
from memory import MemoryAgent
from decision import DecisionAgent
from learning import LearningAgent
from coordinator import AgentCoordinator

try:
    from unknown_detector import UnknownDetector
    HAS_UNKNOWN_DETECTOR = True
except Exception as e:
    HAS_UNKNOWN_DETECTOR = False
    print(f"⚠️ Unknown Detector not available: {e}")

try:
    from gui import AgentGUI
    HAS_GUI = True
except Exception as e:
    HAS_GUI = False
    print(f"⚠️ GUI not available: {e}")

def load_employees_db(db_path="employees_db.json"):
    """Загрузка базы сотрудников"""
    print("\n" + "="*60)
    print("📂 ЗАГРУЗКА БАЗЫ СОТРУДНИКОВ")
    print("="*60)
    if not os.path.exists(db_path):
        print(f"❌ База не найдена: {db_path}")
        print("   Создайте базу через train_faces.py")
        return {}

    try:
        with open(db_path, 'r', encoding='utf-8') as f:
            db = json.load(f)
        
        print(f"✅ Загружено {len(db)} сотрудников:")
        for filename, data in db.items():
            emb_size = len(data.get('embedding', []))
            print(f"   • {data['name']:10s} (embedding: {emb_size} чисел)")
        
        print("="*60 + "\n")
        return db
        
    except Exception as e:
        print(f"❌ Ошибка загрузки базы: {e}")
        print("="*60 + "\n")
        return {}

def check_cameras(cameras_config):
    """Проверка доступности камер"""
    print("\n" + "="*60)
    print("📹 ПРОВЕРКА КАМЕР")
    print("="*60)
    working_cameras = 0
    total_cameras = len(cameras_config)

    for cam_id, cam_config in cameras_config.items():
        source = cam_config['source']
        room_id = cam_config['room_id']
        room_name = cam_config['name']
        
        print(f"\n🔍 Камера {cam_id}: {room_name} ({room_id})")
        print(f"   Источник: {source}")
        
        cap = cv2.VideoCapture(source)
        
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print("   ✅ Камера работает")
                print(f"   📊 Разрешение: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
                print(f"   📊 FPS: {cap.get(cv2.CAP_PROP_FPS)}")
                working_cameras += 1
            else:
                print("   ⚠️ Камера открыта, но не даёт кадр")
        else:
            print("   ❌ Камера не открылась")
        
        cap.release()

    print("\n" + "="*60)
    print(f"📊 ИТОГ: {working_cameras}/{total_cameras} камер работают")
    print("="*60 + "\n")

    return working_cameras > 0

def show_camera_preview(cameras_config, timeout=5):
    """Предварительный просмотр камер"""
    print("\n📹 Запуск превью камер...")
    print("   Нажмите 'q' для досрочного выхода\n")
    caps = {}
    windows = {}

    for cam_id, cam_config in cameras_config.items():
        source = cam_config['source']
        room_name = cam_config['name']
        
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            caps[cam_id] = cap
            window_name = f"{room_name} (ID: {cam_id})"
            windows[cam_id] = window_name
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            print(f"   ✅ {room_name} открыта")
        else:
            print(f"   ❌ {room_name} не открылась")

    if not caps:
        print("   ⚠️ Ни одна камера не открылась!")
        return

    start_time = time.time()
    print(f"   ⏱️ Превью будет показано {timeout} секунд (или нажмите 'q')\n")

    while True:
        for cam_id, cap in caps.items():
            ret, frame = cap.read()
            if ret:
                room_name = windows[cam_id]
                cv2.putText(frame, room_name, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow(windows[cam_id], frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("   👤 Выход по команде пользователя")
            break
        
        if timeout > 0 and (time.time() - start_time) > timeout:
            print("   ⏱️ Таймаут истёк")
            break

    for window_name in windows.values():
        cv2.destroyWindow(window_name)
    for cap in caps.values():
        cap.release()

    print("   ✅ Превью завершено\n")

def main():
    """Основная функция"""
    print("\n" + "="*60)
    print("🤖 ИИ-АГЕНТ - СИСТЕМА РАСПОЗНАВАНИЯ ЛИЦ")
    print("="*60)
    print("\n⚙️ Загрузка конфигурации...")
    config = Config()

    employees_db = load_employees_db()

    if not employees_db:
        print("❌ База сотрудников пуста! Завершение...")
        return

    if not check_cameras(config.CAMERAS):
        print("❌ Нет работающих камер! Завершение...")
        return

    print("\n💡 Хотите увидеть превью с камер?")
    print("   Нажмите Enter для просмотра (5 сек)")
    print("   Или введите 'n' для пропуска")
    preview_choice = input("   Ваш выбор: ").strip().lower()

    if preview_choice != 'n':
        show_camera_preview(config.CAMERAS, timeout=5)

    print("\n🔄 Инициализация агентов...")

    try:
        perception = PerceptionAgent(config, employees_db)
        memory = MemoryAgent(config)
        decision = DecisionAgent(config, memory)
        learning = LearningAgent(config, perception, memory)
        
        if HAS_UNKNOWN_DETECTOR:
            unknown_detector = UnknownDetector(config)
            print("✅ Unknown Detector инициализирован")
        else:
            unknown_detector = None
            print("⚠️ Unknown Detector отключен")
        
        print("✅ Все агенты инициализированы")
        
    except Exception as e:
        print(f"❌ Ошибка инициализации агентов: {e}")
        import traceback
        traceback.print_exc()
        return

    coordinator = AgentCoordinator(
        config,
        perception,
        memory,
        decision,
        learning,
        unknown_detector
    )

    print("\n🚀 ЗАПУСК СИСТЕМЫ...")
    print("="*60)

    try:
        threads = coordinator.start(config.CAMERAS)
        
        print("\n✅ Система запущена!")
        print("   Нажмите Ctrl+C для остановки\n")
        
        if HAS_GUI:
            try:
                gui = AgentGUI(coordinator)
                gui_thread = threading.Thread(target=gui.run, daemon=True)
                gui_thread.start()
                print("   🖥️ GUI запущен")
            except Exception as e:
                print(f"   ⚠️ GUI не запущен: {e}")
        
        print("   🔄 Главный цикл работает...")
        while True:
            try:
                time.sleep(1)
                
                if not hasattr(coordinator, 'running') or not coordinator.running:
                    print("\n⚠️ Координатор остановился")
                    break
                
                status = coordinator.get_system_status()
                if not status.get('running', False):
                    print("\n⚠️ Система остановлена")
                    break
                
                if int(time.time()) % 10 == 0:
                    print(f"   💓 Система работает... (камер: {len(status.get('rooms', {}))})")

            except KeyboardInterrupt:
                print("\n⏳ Остановка по команде пользователя...")
                break
            except Exception as e:
                print(f"⚠️ Ошибка в главном цикле: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(2)
                continue
    
    except KeyboardInterrupt:
        print("\n\n⏳ Остановка по команде пользователя...")
    except Exception as e:
        print(f"\n❌ КРИТИЧЕСКАЯ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()
        input("Нажми Enter для выхода...")
    finally:
        print("\n🛑 Остановка системы...")
        try:
            coordinator.stop()
        except Exception:
            pass
        print("\n✅ ИИ-Агент завершил работу")
        print("="*60 + "\n")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ НЕОБРАБОТАННАЯ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()
        input("Нажми Enter для выхода...")
"""GUI для ИИ-Агента (без захвата камер)"""
import tkinter as tk
from tkinter import ttk
import threading
import time
from PIL import Image, ImageTk
import cv2

class AgentGUI:
    def __init__(self, coordinator):
        self.coordinator = coordinator
        self.root = None
        self.room_frames = {}
        self.alert_label = None
        self.running = True
        self.last_alert = {}
        self.latest_frames = {}
        self.video_labels = {}

    def run(self):
        """Запуск GUI"""
        self.root = tk.Tk()
        self.root.title("🤖 ИИ-Агент - Система контроля доступа")
        self.root.geometry("1200x800")
        
        # Заголовок
        title = tk.Label(
            self.root,
            text="🛡️ СИСТЕМА КОНТРОЛЯ ДОСТУПА",
            font=("Arial", 20, "bold"),
            pady=10
        )
        title.pack()
        
        # Зона уведомлений
        alert_frame = tk.Frame(self.root, bg="yellow", pady=10)
        alert_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.alert_label = tk.Label(
            alert_frame,
            text="✅ Система работает нормально",
            font=("Arial", 14),
            bg="yellow"
        )
        self.alert_label.pack()
        
        # Статус комнат
        rooms_frame = tk.Frame(self.root)
        rooms_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Создаём окна для каждой комнаты
        for cam_id, cam_config in self.coordinator.cameras.items():
            room_frame = self._create_room_frame(rooms_frame, cam_id, cam_config)
            room_frame.pack(fill=tk.BOTH, expand=True, pady=5)
            self.room_frames[cam_id] = room_frame
        
        # Запускаем обновление
        self._update_video()  # Обновление видео (от координатора)
        self._update_gui()    # Обновление статуса
        
        print("   🖥️ GUI запущен")
        self.root.mainloop()

    def _create_room_frame(self, parent, cam_id, cam_config):
        """Создание окна комнаты"""
        room_id = cam_config['room_id']
        room_name = cam_config['name']
        
        frame = tk.LabelFrame(
            parent,
            text=f"📹 {room_name} ({room_id})",
            font=("Arial", 12, "bold"),
            padx=10,
            pady=10
        )
        
        # Контейнер для видео и статуса
        content_frame = tk.Frame(frame)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # 📹 ВИДЕО метка (чёрный фон пока нет кадра)
        video_label = tk.Label(content_frame, bg="black", width=320, height=240)
        video_label.pack(fill=tk.BOTH, expand=True)
        self.video_labels[cam_id] = video_label
        
        # Статус комнаты
        status_label = tk.Label(
            content_frame,
            text="⏳ Загрузка...",
            font=("Arial", 11),
            fg="gray",
            pady=5
        )
        status_label.pack(fill=tk.X)
        
        frame.status_label = status_label
        frame.video_label = video_label
        frame.last_person = None
        frame.last_update = time.time()
        
        return frame

    def update_frame(self, cam_id, frame):
        """
        Обновление кадра от координатора
        Вызывается из coordinator.py
        """
        if not self.running or cam_id not in self.video_labels:
            return
        
        try:
            # Конвертируем BGR → RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Изменяем размер
            frame = cv2.resize(frame, (320, 240))
            
            # Конвертируем в формат для tkinter
            img = Image.fromarray(frame)
            imgtk = ImageTk.PhotoImage(image=img)
            
            # Обновляем метку
            self.video_labels[cam_id].imgtk = imgtk
            self.video_labels[cam_id].config(image=imgtk)
            
        except Exception as e:
            print(f"Frame update error: {e}")

    def _update_video(self):
        """Обновление видео (получаем кадры от координатора)"""
        if not self.running or self.root is None:
            return
        
        try:
            # Получаем последние кадры от координатора
            if hasattr(self.coordinator, 'latest_frames'):
                for cam_id, frame in self.coordinator.latest_frames.items():
                    if frame is not None:
                        self.update_frame(cam_id, frame)
        except Exception as e:
            print(f"Video update error: {e}")
        
        # Обновляем каждые 50мс (~20 FPS)
        self.root.after(50, self._update_video)

    def _update_room_status(self, cam_id, person_name, has_access=None, is_unknown=False, is_time_violation=False, time_violation_msg=""):
        """Обновление статуса комнаты"""
        if cam_id not in self.room_frames:
            return
        
        frame = self.room_frames[cam_id]
        
        if person_name is None:
            frame.config(bg="#90EE90")
            frame.status_label.config(
                text="🟢 Комната пуста",
                fg="green",
                bg="#90EE90"
            )
            frame.last_person = None
        else:
            if is_unknown:
                # 🔴 НЕИЗВЕСТНЫЙ
                frame.config(bg="#FF6B6B")
                frame.status_label.config(
                    text=f"🚨 НЕИЗВЕСТНЫЙ - НАРУШИТЕЛЬ!",
                    fg="red",
                    bg="#FF6B6B"
                )
                self._show_alert(f"🚨 НЕИЗВЕСТНЫЙ человек!", cam_id)
            
            elif is_time_violation:
                # 🟠 НАРУШЕНИЕ ВРЕМЕНИ (расписания)
                frame.config(bg="#FFA500")  # Оранжевый
                status_text = f"⚠️ {person_name} - ВНЕ ГРАФИКА!"
                if time_violation_msg:
                    status_text += f"\n{time_violation_msg}"
                
                frame.status_label.config(
                    text=status_text,
                    fg="darkred",
                    bg="#FFA500"
                )
                self._show_alert(f"⚠️ {person_name} - нарушение расписания!", cam_id)
            
            elif has_access is True:
                # 🟢 РАЗРЕШЁН ДОСТУП
                frame.config(bg="#90EE90")
                frame.status_label.config(
                    text=f"✅ {person_name} находится в комнате",
                    fg="darkgreen",
                    bg="#90EE90"
                )
            
            elif has_access is False:
                # 🔴 НЕТ ДОСТУПА В ЭТУ КОМНАТУ
                frame.config(bg="#FF6B6B")
                frame.status_label.config(
                    text=f"🚨 {person_name} - НАРУШИТЕЛЬ!",
                    fg="red",
                    bg="#FF6B6B"
                )
                self._show_alert(f"🚨 {person_name} - нарушение доступа!", cam_id)
            
            else:
                # 🟢 Просто человек в комнате
                frame.config(bg="#90EE90")
                frame.status_label.config(
                    text=f"👤 {person_name} в комнате",
                    fg="green",
                    bg="#90EE90"
                )
        
        frame.last_update = time.time()

    def _show_alert(self, message, cam_id=None):
        """Показ уведомления"""
        if cam_id:
            now = time.time()
            if cam_id in self.last_alert:
                if now - self.last_alert[cam_id] < 10:
                    return
            self.last_alert[cam_id] = now
        
        if self.alert_label:
            self.alert_label.config(
                text=message,
                bg="red",
                fg="white",
                font=("Arial", 16, "bold")
            )
            self.root.after(5000, self._clear_alert)

    def _clear_alert(self):
        """Очистка уведомления"""
        if self.alert_label:
            self.alert_label.config(
                text="✅ Система работает нормально",
                bg="yellow",
                fg="black",
                font=("Arial", 14)
            )

    def _update_gui(self):
        """Периодическое обновление статуса"""
        if not self.running or self.root is None:
            return
        
        try:
            rooms_status = self.coordinator.get_all_rooms_status()
            
            for cam_id, status in rooms_status.items():
                person = status.get('person')
                has_access = status.get('has_access')
                is_unknown = status.get('is_unknown', False)
                
                # 🔥 ПОЛУЧАЕМ ИНФОРМАЦИЮ О НАРУШЕНИИ ВРЕМЕНИ
                is_time_violation = status.get('is_time_violation', False)
                time_violation_msg = status.get('time_violation_msg', '')
                
                self._update_room_status(
                    cam_id,
                    person,
                    has_access,
                    is_unknown,
                    is_time_violation,
                    time_violation_msg
                )
        
        except Exception as e:
            print(f"GUI update error: {e}")
            import traceback
            traceback.print_exc()
        
        self.root.after(500, self._update_gui)
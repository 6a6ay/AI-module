"""Обучение системы на нескольких фото каждого человека"""

import cv2
import json
import os
import numpy as np
from deepface import DeepFace
from datetime import datetime

print("\n" + "="*60)
print("📸 ОБУЧЕНИЕ НА НОВЫХ ФОТО")
print("="*60)

# Папка с фото для обучения
TRAINING_FOLDER = "training_photos"

# Создаём папку если нет
if not os.path.exists(TRAINING_FOLDER):
    os.makedirs(TRAINING_FOLDER)
    print(f"📁 Создана папка: {TRAINING_FOLDER}")
    print("\n📋 ИНСТРУКЦИЯ:")
    print(f"1. Положи в папку '{TRAINING_FOLDER}' фото сотрудников")
    print("   - per1_photo1.jpg, per1_photo2.jpg, ... (фото per1)")
    print("   - per2_photo1.jpg, per2_photo2.jpg, ... (фото per2)")
    print("   - per3_photo1.jpg, per3_photo2.jpg, ... (фото per3)")
    print("2. Запусти скрипт снова")
    print("="*60)
    exit()

# Загружаем старую базу
DB_FILE = "employees_db.json"
if os.path.exists(DB_FILE):
    with open(DB_FILE, "r", encoding='utf-8') as f:
        employees_db = json.load(f)
    print(f"✅ Загружена старая база ({len(employees_db)} записей)")
else:
    employees_db = {}
    print("📝 Создаём новую базу")

# Собираем фото для каждого человека
person_photos = {}
for filename in os.listdir(TRAINING_FOLDER):
    if filename.endswith(('.jpg', '.jpeg', '.png')):
        # Определяем человека по имени файла
        if filename.startswith('per1'):
            person = 'per1'
        elif filename.startswith('per2'):
            person = 'per2'
        elif filename.startswith('per3'):
            person = 'per3'
        else:
            continue
        
        if person not in person_photos:
            person_photos[person] = []
        
        photo_path = os.path.join(TRAINING_FOLDER, filename)
        person_photos[person].append(photo_path)
        print(f"📷 Найдено: {filename} → {person}")

if not person_photos:
    print("\n❌ Не найдено фото в папке training_photos!")
    print(f"   Положи туда фото с именами: per1_*.jpg, per2_*.jpg, per3_*.jpg")
    exit()

print(f"\n Найдено людей: {len(person_photos)}")
for person, photos in person_photos.items():
    print(f"   {person}: {len(photos)} фото")

# Обрабатываем каждого человека
print("\n⏳ Обработка фото...")
new_embeddings = {}

for person, photo_paths in person_photos.items():
    print(f"\n👤 {person} ({len(photo_paths)} фото):")
    
    embeddings = []
    successful_photos = 0
    
    for i, photo_path in enumerate(photo_paths, 1):
        try:
            print(f"   [{i}/{len(photo_paths)}] {os.path.basename(photo_path)}...", end=" ")
            
            # Загружаем фото
            img = cv2.imread(photo_path)
            if img is None:
                print("❌ Не удалось загрузить")
                continue
            
            # Создаём embedding
            result = DeepFace.represent(
                img_path=img,
                model_name='Facenet',
                detector_backend='mtcnn',
                enforce_detection=True,
                align=True
            )
            
            if result and len(result) > 0:
                embedding = result[0]['embedding']
                embeddings.append(embedding)
                successful_photos += 1
                print(f"✅ (уверенность: {result[0].get('confidence', 'N/A')})")
            else:
                print("❌ Лицо не найдено")
        
        except Exception as e:
            print(f"❌ Ошибка: {str(e)[:40]}")
    
    if embeddings:
        # Усредняем embeddings
        avg_embedding = np.mean(embeddings, axis=0).tolist()
        
        new_embeddings[person] = {
            'name': person,
            'embedding': avg_embedding,
            'samples': successful_photos,
            'trained_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        print(f"   ✅ Создан embedding (среднее из {successful_photos} фото)")
    else:
        print(f"   ❌ Не удалось создать embedding для {person}")

# Сохраняем новую базу
if new_embeddings:
    # Обновляем базу
    for person, data in new_embeddings.items():
        employees_db[f"{person}.jpg"] = data
    
    # Сохраняем
    with open(DB_FILE, "w", encoding='utf-8') as f:
        json.dump(employees_db, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*60}")
    print(f"✅ БАЗА ОБНОВЛЕНА!")
    print(f"   Всего сотрудников: {len(employees_db)}")
    print(f"   Обучено: {len(new_embeddings)} человек")
    print(f"   Файл: {DB_FILE}")
    print("="*60)
    
    # Копируем в папку ai_agent
    import shutil
    ai_agent_db = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ai_agent", DB_FILE)
    shutil.copy(DB_FILE, ai_agent_db)
    print(f"📋 Скопировано в ai_agent/")
    
else:
    print("\n❌ Не удалось обучить ни одного человека!")
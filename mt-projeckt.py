import cv2  # бібліотека для роботи із зображеннями
import numpy as np  # бібліотека для роботи з масивами
import os  # робота з файлами та шляхами


# HSV діапазони кольорів (словник кольорів)
HSV_COLORS = {
    'червоний':   [(0, 100, 50), (8, 255, 255), (170, 100, 50), (180, 255, 255)],
    'помаранчевий': [(9, 100, 100), (20, 255, 255)],
    'жовтий':     [(21, 100, 100), (33, 255, 255)],
    'зелений':    [(34, 50, 50), (85, 255, 255)],
    'блакитний':  [(86, 50, 50), (105, 255, 255)],
    'синій':      [(106, 50, 50), (130, 255, 255)],
    'фіолетовий': [(131, 50, 50), (148, 255, 255)],
    'рожевий':    [(149, 50, 50), (169, 255, 255)],
    'білий':      [(0, 0, 200), (180, 30, 255)],
    'чорний':     [(0, 0, 0), (180, 255, 40)],
}


# функція створює маску для вибраного кольору
def get_mask(hsv, color):

    # отримуємо HSV діапазон кольору зі словника
    ranges = HSV_COLORS.get(color)

    # якщо кольору немає — повернути None
    if not ranges:
        return None

    # якщо діапазонів 4 — колір має 2 діапазони (наприклад червоний)
    if len(ranges) == 4:

        # перша маска
        m1 = cv2.inRange(
            hsv,
            np.array(ranges[0], dtype=np.uint8),
            np.array(ranges[1], dtype=np.uint8)
        )

        # друга маска
        m2 = cv2.inRange(
            hsv,
            np.array(ranges[2], dtype=np.uint8),
            np.array(ranges[3], dtype=np.uint8)
        )

        # об'єднуємо обидві маски
        mask = m1 + m2

    else:
        # звичайна маска для кольорів з одним діапазоном
        mask = cv2.inRange(
            hsv,
            np.array(ranges[0], dtype=np.uint8),
            np.array(ranges[1], dtype=np.uint8)
        )

    # видалення дрібного шуму
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((5, 5), np.uint8)
    )

    # повертаємо готову маску
    return mask


# функція шукає об'єкти на масці
def find_objects(mask, min_area=200):

    # пошук контурів
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,       # тільки зовнішні контури
        cv2.CHAIN_APPROX_SIMPLE  # спрощення контуру
    )

    # залишаємо тільки великі об'єкти
    return [c for c in contours if cv2.contourArea(c) >= min_area]


# очікування клавіші або закриття вікна
def wait_key(windows, delay=50):

    while True:

        # чекаємо натискання клавіші
        k = cv2.waitKey(delay)

        # якщо клавішу натиснуто
        if k != -1:
            return k

        # перевіряємо чи закрито вікно
        for w in windows:
            try:
                if cv2.getWindowProperty(w, cv2.WND_PROP_VISIBLE) < 1:
                    return -1
            except:
                return -1


# обробка зображення
def process_image(path):

    # завантаження зображення
    img = cv2.imread(path)

    # якщо зображення не завантажилось
    if img is None:
        raise FileNotFoundError(f'Файл не знайдено: {path}')

    # перетворення зображення з BGR в HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # копія зображення для малювання контурів
    result = img.copy()

    # порожня загальна маска
    combined_mask = np.zeros(img.shape[:2], dtype=np.uint8)

    # введення кольорів користувачем
    colors_input = input("кольори через пробіл: ").strip().lower()

    # вихід назад
    if not colors_input or colors_input in ('q', 'back'):
        return

    # розділяємо рядок по пробілах
    colors = colors_input.split()

    # загальний лічильник об'єктів
    total = 0

    # цикл по кольорах
    for color in colors:

        # створюємо маску кольору
        mask = get_mask(hsv, color)

        # якщо колір невідомий
        if mask is None:
            print(f"  {color} — не знаю такого кольору")
            continue

        # пошук об'єктів
        contours = find_objects(mask)

        # виведення кількості знайдених об'єктів
        print(f"  {color}: {len(contours)} шт.")

        # додаємо до загального числа
        total += len(contours)

        # порожня маска
        clean_mask = np.zeros_like(mask)

        # малюємо знайдені об'єкти білим
        cv2.drawContours(
            clean_mask,
            contours,
            -1,
            255,
            cv2.FILLED
        )

        # об'єднуємо маски
        combined_mask = cv2.bitwise_or(combined_mask, clean_mask)

        # малюємо контури на зображенні
        cv2.drawContours(
            result,
            contours,
            -1,
            (255, 0, 255),  # фіолетовий колір
            3               # товщина лінії
        )

    # якщо вибрано кілька кольорів
    if len(colors) > 1:
        print(f"  разом: {total}")

    # створюємо вікна
    cv2.namedWindow('result', cv2.WINDOW_NORMAL)
    cv2.namedWindow('mask', cv2.WINDOW_NORMAL)

    # показуємо результат
    cv2.imshow('result', result)

    # показуємо маску
    cv2.imshow('mask', combined_mask)

    print("будь-яка клавіша щоб продовжити...")

    # чекаємо клавішу
    wait_key(['result', 'mask'])

    # закриваємо всі вікна
    cv2.destroyAllWindows()


# головна функція програми
def main():

    print("детектор кольору")

    # нескінченний цикл
    while True:

        # введення шляху до файлу
        path = input("\nфайл (q для виходу): ").strip()

        # якщо нічого не введено
        if not path:
            continue

        # вихід з програми
        if path.lower() in ('q', 'quit'):
            break

        # перевірка існування файлу
        if not os.path.exists(path):
            print("файл не знайдено")
            continue

        # обробка зображення
        process_image(path)


# якщо файл запущено напряму
if __name__ == "__main__":

    # запуск програми
    main()
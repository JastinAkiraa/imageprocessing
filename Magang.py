import cv2
import numpy as np
from datetime import datetime

# Inisialisasi video capture (gunakan webcam atau video file)
cap = cv2.VideoCapture(0)

# Inisialisasi frame sebelumnya untuk membandingkan perubahan
_, prev_frame = cap.read()
prev_hsv = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2HSV)

# Buka file untuk mencatat perubahan
log_file = open("log_perubahan_hsv.txt", "w")
log_file.write(f"{'='*80}\n")
log_file.write("Log Perubahan Bentuk dan Warna (HSV)\n")
log_file.write(f"{'='*80}\n")
log_file.write(f"{'Waktu Deteksi':<25}{'Luas Area (piksel)':<20}{'Perubahan HSV (H, S, V)':<30}\n")
log_file.write(f"{'-'*80}\n")

while True:
    # Baca frame saat ini
    ret, frame = cap.read()
    if not ret:
        break

    # Konversi frame ke grayscale untuk deteksi bentuk
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Perubahan warna dalam HSV ( Hue, Saturation, Value)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Hitung perbedaan bentuk menggunakan threshold
    diff_gray = cv2.absdiff(cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY), gray)
    _, thresh = cv2.threshold(diff_gray, 30, 255, cv2.THRESH_BINARY)

    # Deteksi kontur dari area perubahan
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Gambarkan kontur di frame asli dan catat log jika ada perubahan
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 500:  # Untuk Area Kontur lebih kecil <500 akan dibiarkan
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(frame, "Perubahan Terdeteksi", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Hitung rata-rata warna sebelum dan setelah perubahan di ruang HSV
            prev_color_hsv = cv2.mean(prev_hsv[y:y + h, x:x + w])[:3]
            current_color_hsv = cv2.mean(hsv[y:y + h, x:x + w])[:3]

            # Perubahan warna dihitung sebagai perbedaan absolut di ruang HSV
            color_change_hsv = tuple(abs(int(current_color_hsv[i] - prev_color_hsv[i])) for i in range(3))

            # Catat log perubahan dengan format rapi
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_file.write(f"{timestamp:<25}{int(area):<20}{color_change_hsv}\n")
            print(f"Perubahan Terdeteksi: {timestamp}, Luas Area: {int(area)} piksel, Perubahan HSV: {color_change_hsv}")

    # Menampilkan hasil
    cv2.imshow("Frame Asli (BGR)", frame)
    cv2.imshow("Frame Threshold (Perubahan Bentuk)", thresh)
    cv2.imshow("Frame HSV", hsv)

    # Update frame sebelumnya
    prev_hsv = hsv.copy()
    prev_frame = frame.copy()

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

# Tutup file log dan sumber video
log_file.write(f"{'='*80}\n")
log_file.close()
cap.release()
cv2.destroyAllWindows()

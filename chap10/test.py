import cv2

# Haar Cascade 얼굴 검출기 로드
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# 웹캠 실행
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 얼굴 검출
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # 검출된 얼굴에 모자이크 적용
    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        # 얼굴 축소
        small = cv2.resize(face, (10, 10))

        # 다시 확대하여 모자이크 효과
        mosaic = cv2.resize(
            small,
            (w, h),
            interpolation=cv2.INTER_NEAREST
        )

        frame[y:y+h, x:x+w] = mosaic

    cv2.imshow("Face Mosaic", frame)

    # q 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
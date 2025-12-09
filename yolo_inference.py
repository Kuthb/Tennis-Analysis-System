from ultralytics import YOLO


model=YOLO(r'C:\Users\Dell\Desktop\Tennis\models\last.pt')
result=model.predict(r"C:\Users\Dell\Desktop\Tennis\input_videos\input_video.mp4",conf=0.2,save=True)
print(result)
print('boxes')
for box in result[0].boxes:
    print(box)
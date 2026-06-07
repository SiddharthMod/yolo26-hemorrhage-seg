from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("model/yolo26s-sem.pt")
    results = model.train(data="dataset/data.yaml", epochs=150, imgsz=512, batch=-1, workers=0)

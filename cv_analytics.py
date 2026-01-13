import cv2
from ultralytics import YOLO
import pandas as pd
from datetime import datetime

# 1. Load the AI Model
print("Loading AI Model...")
model = YOLO('yolov8n.pt') 

# 2. Setup Camera
cap = cv2.VideoCapture(0)
data_log = []

print("--- System Active ---")
print("Press 'q' to stop the program and save the data.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    
    results = model(frame, classes=[0], verbose=False)
    
    
    count = len(results[0].boxes)

    
    timestamp = datetime.now().strftime("%H:%M:%S")
    data_log.append({"Time": timestamp, "Pedestrian_Count": count})

   
    annotated_frame = results[0].plot()
    
  
    cv2.putText(annotated_frame, f"Live Count: {count}", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

  
    cv2.imshow("Pedestrian Traffic Analytics", annotated_frame)

    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()


df = pd.DataFrame(data_log)
df.to_csv("traffic_analysis.csv", index=False)

print("-" * 30)
print("SUCCESS!")
print(f"Total frames analyzed: {len(data_log)}")
print("Data saved to: traffic_analysis.csv")
print("-" * 30)
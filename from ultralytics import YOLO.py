import cv2
from ultralytics import YOLO
import pandas as pd
from datetime import datetime

# Load the model - this will auto-download the 'yolov8n.pt' file
model = YOLO('yolov8n.pt') 

# List to store our traffic data
data_log = []

# 0 is your default laptop webcam
cap = cv2.VideoCapture(0)

print("AI is running. Press 'q' to stop and save data.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Run detection (class 0 is person)
    results = model(frame, classes=[0], verbose=False)

    # Get count of people
    person_count = len(results[0].boxes)

    # Log data with timestamp
    now = datetime.now().strftime("%H:%M:%S")
    data_log.append({"Time": now, "Count": person_count})

    # Display the results on screen
    annotated_frame = results[0].plot()
    cv2.putText(annotated_frame, f"Traffic: {person_count}", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow("Pedestrian Analytics for CV", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Save the data to CSV for your Data Analyst portfolio
df = pd.DataFrame(data_log)
df.to_csv("traffic_data.csv", index=False)
print("Success! Data saved to traffic_data.csv")
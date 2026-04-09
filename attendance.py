import tkinter as tk
import csv
import cv2
import os
import numpy as np
from PIL import Image
import pandas as pd
import datetime
import time
import threading

# Ensure required folders exist
os.makedirs("TrainingImages", exist_ok=True)
os.makedirs("ImagesUnknown", exist_ok=True)

# Setup GUI window
window = tk.Tk()
window.title("Student Attendance Using Face Recognition System")
window.geometry('800x500')
window.configure(background='green')
window.grid_rowconfigure(0, weight=1)
window.grid_columnconfigure(0, weight=1)

def clear():
    std_name.delete(0, 'end')
    label4.configure(text="")

def clear2():
    std_number.delete(0, 'end')
    label4.configure(text="")

def takeImage():
    name = std_name.get()
    Id = std_number.get()
    if name.isalpha() and Id.isdigit():
        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            label4.configure(text="Error: Cannot open camera")
            return

        detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
        sampleNum = 0

        while True:
            ret, img = cam.read()
            if not ret:
                label4.configure(text="Error: Failed to capture frame")
                break

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.1, 3)
            for (x, y, w, h) in faces:
                sampleNum += 1
                face_img = gray[y:y+h, x:x+w]
                cv2.imwrite(f"TrainingImages/{name}.{Id}.{sampleNum}.jpg", face_img)
                cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.imshow('Capturing Face', img)
            if cv2.waitKey(100) & 0xFF == ord('q') or sampleNum >= 50:
                break

        cam.release()
        cv2.destroyAllWindows()

        file_exists = os.path.isfile('studentDetailss.csv')
        with open('studentDetailss.csv', 'a+', newline='') as csvFile:
            writer = csv.writer(csvFile)
            if not file_exists:
                writer.writerow(['ID', 'NAME'])
            writer.writerow([Id, name])

        label4.configure(text=f"Image saved: {name} with ID: {Id}")
    else:
        label4.configure(text="Enter a valid name (alphabets only) and ID (digits only)")

def getImagesAndLabels(path):
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
    faces = []
    Ids = []
    for imagePath in imagePaths:
        pilImage = Image.open(imagePath).convert('L')
        imageNp = np.array(pilImage, 'uint8')
        Id = int(os.path.split(imagePath)[-1].split(".")[1])
        faces.append(imageNp)
        Ids.append(Id)
    return faces, Ids

def trainImage():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, Ids = getImagesAndLabels("TrainingImages")
    if faces:
        recognizer.train(faces, np.array(Ids))
        recognizer.save("Trainner.yml")
        label4.configure(text="Image trained successfully!")
    else:
        label4.configure(text="No images found for training!")

def trackImage():
    def run_tracking():
        try:
            recognizer = cv2.face.LBPHFaceRecognizer_create()
            recognizer.read("Trainner.yml")
            faceCascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
            df = pd.read_csv("studentDetailss.csv")
            font = cv2.FONT_HERSHEY_SIMPLEX
            cam = cv2.VideoCapture(0)

            if not cam.isOpened():
                label4.after(0, label4.configure, {'text': "Error: Cannot open camera"})
                return

            col_names = ['Id', 'Name', 'Date', 'Time']
            attendance = pd.DataFrame(columns=col_names)

            while True:
                ret, img = cam.read()
                if not ret:
                    label4.after(0, label4.configure, {'text': "Error: Failed to read frame"})
                    break

                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = faceCascade.detectMultiScale(gray, 1.1, 3)

                for (x, y, w, h) in faces:
                    name = "Unknown"
                    Id, conf = recognizer.predict(gray[y:y+h, x:x+w])

                    if conf < 60:
                        ts = time.time()
                        date = datetime.datetime.fromtimestamp(ts).strftime('%d-%m-%Y')
                        timeStamp = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')
                        matched = df[df['ID'] == Id]

                        if not matched.empty:
                            name = matched.iloc[0]['NAME']
                            if not ((attendance['Id'] == Id) & (attendance['Date'] == date)).any():
                                attendance.loc[len(attendance)] = [Id, name, date, timeStamp]
                                with open('AttendanceFile.csv', 'a+', newline='') as f:
                                    writer = csv.writer(f)
                                    writer.writerow([Id, name, date, timeStamp])
                                label4.after(0, label4.configure, {'text': f"Attendance marked for {name}"})
                        cv2.putText(img, f"{Id}-{name}", (x, y - 10), font, 0.8, (255, 255, 255), 1)

                    else:
                        Id = 'Unknown'
                        if conf > 65:
                            noOfFile = len(os.listdir("ImagesUnknown")) + 1
                            cv2.imwrite(f"ImagesUnknown/Image{noOfFile}.jpg", img[y:y+h, x:x+w])
                            label4.after(0, label4.configure, {'text': "Unknown face detected!"})
                        cv2.putText(img, str(Id), (x, y - 10), font, 0.8, (0, 0, 255), 1)

                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

                cv2.imshow('Face Recognition Attendance', img)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            cam.release()
            cv2.destroyAllWindows()
        except Exception as e:
            label4.after(0, label4.configure, {'text': f"Error: {e}"})

    threading.Thread(target=run_tracking).start()

# GUI Layout
tk.Label(window, text="Name :", bg="green", fg="black", width=10, font=('Helvetica', 16)).place(x=83, y=40)
std_name = tk.Entry(window, bg="yellow", fg="black", width=25, font=('Helvetica', 14))
std_name.place(x=280, y=41)

tk.Label(window, text="Matric Number :", bg="green", fg="black", width=14, font=('Helvetica', 16)).place(x=100, y=90)
std_number = tk.Entry(window, bg="yellow", fg="black", width=25, font=('Helvetica', 14))
std_number.place(x=280, y=91)

tk.Button(window, text="CLEAR", command=clear, bg="red", fg="white", width=8, font=('Helvetica', 10)).place(x=580, y=42)
tk.Button(window, text="CLEAR", command=clear2, bg="red", fg="white", width=8, font=('Helvetica', 10)).place(x=580, y=92)

tk.Label(window, text="Notification", bg="green", fg="red", width=10, font=('Helvetica', 20, 'underline')).place(x=320, y=155)
label4 = tk.Label(window, text="", bg="yellow", fg="black", width=55, height=4, font=('Helvetica', 14, 'italic'))
label4.place(x=95, y=205)

tk.Button(window, text="CAPTURE IMAGE", command=takeImage, bg="yellow", fg="black", width=15, height=3, font=('Helvetica', 12)).place(x=130, y=360)
tk.Button(window, text="TRAINED IMAGE", command=trainImage, bg="yellow", fg="black", width=15, height=3, font=('Helvetica', 12)).place(x=340, y=360)
tk.Button(window, text="TRACK IMAGE", command=trackImage, bg="yellow", fg="black", width=12, height=3, font=('Helvetica', 12)).place(x=550, y=360)

window.mainloop()

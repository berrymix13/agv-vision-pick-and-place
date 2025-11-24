from ultralytics import YOLO
import os
import cv2
import torch

detect_model = YOLO("./yolo11n_pose_cube.yaml")

train_results = detect_model.train(
    data="/dataset/data.yaml",  # path to dataset YAML
    epochs=500,  # number of training epochs
    imgsz=640,  # training image size
    device=[0,1],  # device to run on, i.e. device=0 or device=0,1,2,3 or device=cpu
    batch=64,
    project="./runs/",
    name="yolo11n_640_500ep",
    seed = 123,
    patience = 30,
    lr0 = 0.001,
    lrf = 0.001,
)


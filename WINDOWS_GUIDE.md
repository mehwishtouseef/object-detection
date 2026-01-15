# YOLOv3 Object Detection - Easy Windows Guide

## What is This Project?

This project helps you detect and identify objects in images, videos, or live webcam feed using artificial intelligence. It uses **YOLOv3** (You Only Look Once version 3), which is a fast and accurate object detection algorithm that can recognize 80 different types of objects like:

- People
- Cars, bikes, trucks
- Animals (dogs, cats, horses, birds, etc.)
- Common objects (chairs, tables, phones, laptops, etc.)
- And many more!

### How Does It Work?

1. **Input**: You provide an image, video, or use your webcam
2. **Processing**: The AI model analyzes the input and finds objects
3. **Output**: It draws boxes around detected objects with labels and confidence scores

---

## Prerequisites (What You Need)

### 1. Python Installation
- Download and install **Python 3.7 or higher** from [python.org](https://www.python.org/downloads/)
- During installation, make sure to check the box "Add Python to PATH"

### 2. Required Python Libraries
You need these libraries:
- **OpenCV** (for image/video processing)
- **NumPy** (for mathematical operations)

---

## Step-by-Step Installation Guide for Windows

### Step 1: Open Command Prompt
1. Press `Win + R` keys together
2. Type `cmd` and press Enter
3. This opens the Command Prompt (black terminal window)

### Step 2: Navigate to Project Directory
```cmd
cd "C:\path\to\YOLOv3-Object-Detection-with-OpenCV-master"
```
Replace `C:\path\to\` with the actual location where you saved this project folder.

**Example:**
```cmd
cd "C:\Users\YourName\Downloads\YOLOv3-Object-Detection-with-OpenCV-master"
```

### Step 3: Install Required Libraries
Run these commands one by one:

```cmd
pip install opencv-python
pip install numpy
```

Wait for each command to finish installing before running the next one.

### Step 4: Verify Model Files
Make sure these files exist in the `yolov3-coco` folder:
- `yolov3.weights` (248 MB file - the AI model)
- `yolov3.cfg` (configuration file)
- `coco-labels` (list of object names)

**If `yolov3.weights` is missing:**
Download it from: [YOLOv3 Weights](https://pjreddie.com/media/files/yolov3.weights)
Place it in the `yolov3-coco` folder.

---

## How to Run the Project

### Option 1: Detect Objects in an Image

```cmd
python yolo.py --image-path="path\to\your\image.jpg"
```

**Example:**
```cmd
python yolo.py --image-path="test_image.jpg"
```

**Result:** The program will save a new image called `output_test_image.jpg` with detected objects marked.

### Option 2: Detect Objects in a Video

```cmd
python yolo.py --video-path="path\to\your\video.mp4"
```

**Example:**
```cmd
python yolo.py --video-path="C:\Users\YourName\Videos\my_video.mp4"
```

**Result:** The program will create `output.avi` with detected objects marked in each frame.

### Option 3: Real-Time Detection with Webcam

```cmd
python yolo.py
```

**Result:** Your webcam will open, and objects will be detected in real-time.
- Press `q` to quit the webcam window

---

## Advanced Options

### Adjust Detection Sensitivity

**Confidence Threshold** (default: 0.5)
- Higher value = fewer detections, but more accurate
- Lower value = more detections, but may include false positives

```cmd
python yolo.py --image-path="test.jpg" --confidence=0.7
```

### Show Processing Time

```cmd
python yolo.py --image-path="test.jpg" --show-time=True
```

### Custom Output Location for Videos

```cmd
python yolo.py --video-path="input.mp4" --video-output-path="C:\Users\YourName\Desktop\result.avi"
```

---

## Understanding the Output

When you run object detection, you'll see:

1. **Bounding Box**: Colored rectangle around each detected object
2. **Label**: Name of the object (e.g., "person", "car")
3. **Confidence Score**: Number showing how sure the AI is (e.g., 0.95 = 95% confident)

**Example Output:**
```
person: 0.9567
car: 0.8234
dog: 0.7891
```

---

## Troubleshooting Common Issues

### Problem 1: "Python is not recognized"
**Solution:** Python is not added to PATH. Reinstall Python and check "Add Python to PATH" during installation.

### Problem 2: "No module named cv2"
**Solution:** OpenCV is not installed. Run:
```cmd
pip install opencv-python
```

### Problem 3: "Image cannot be loaded"
**Solution:**
- Check if the image path is correct
- Use full path with quotes if path contains spaces
- Make sure the file exists

### Problem 4: Webcam doesn't open
**Solution:**
- Make sure no other program is using the webcam
- Check if your antivirus is blocking camera access
- Grant Python permission to access the camera

### Problem 5: "Config file cannot be loaded"
**Solution:** Make sure `yolov3.cfg` and `yolov3.weights` files are in the `yolov3-coco` folder.

### Problem 6: Slow Performance
**Solution:**
- Use smaller images/videos for testing
- Close other heavy programs running on your computer
- Consider using a GPU-enabled version for faster processing

---

## Complete Examples

### Example 1: Detect People in a Photo
```cmd
python yolo.py --image-path="family_photo.jpg" --confidence=0.6
```

### Example 2: Analyze Traffic Video
```cmd
python yolo.py --video-path="traffic.mp4" --video-output-path="traffic_analyzed.avi"
```

### Example 3: Live Detection with Time Display
```cmd
python yolo.py --show-time=True
```

---

## What Objects Can Be Detected?

The model can detect 80 different types of objects including:

**People & Animals:**
- person, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe

**Vehicles:**
- bicycle, car, motorcycle, airplane, bus, train, truck, boat

**Indoor Objects:**
- chair, couch, potted plant, bed, dining table, toilet, TV, laptop, mouse, keyboard, cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush

**Outdoor Objects:**
- traffic light, fire hydrant, stop sign, parking meter, bench

**Sports:**
- frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket

**Food:**
- bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake

**And more!**

---

## Tips for Best Results

1. **Good Lighting**: Make sure images/videos are well-lit
2. **Clear Objects**: Objects should not be too far away or too small
3. **Quality Input**: Use high-resolution images for better detection
4. **Single Run First**: Test with one image before processing multiple videos
5. **Check Examples**: Look at the output images already in the project folder (output_test_horses.jpg, etc.) to see what to expect

---

## Project Structure

```
YOLOv3-Object-Detection-with-OpenCV-master/
│
├── yolo.py                      # Main program file
├── yolo_utils.py               # Helper functions
├── README.md                   # Original documentation
├── WINDOWS_GUIDE.md           # This guide (Windows specific)
│
├── yolov3-coco/               # Model files folder
│   ├── yolov3.weights         # AI model (248 MB)
│   ├── yolov3.cfg            # Configuration
│   ├── coco-labels           # List of detectable objects
│   └── get_model.sh          # Download script (for Linux)
│
├── test_image.jpg            # Sample test images
├── test_horses.jpg
├── test_person.jpg
│
└── output_test_image.jpg     # Example output files
    output_test_horses.jpg
    output_test_person.jpg
```

---

## Quick Start Summary

1. Install Python 3.7+
2. Open Command Prompt
3. Navigate to project folder: `cd path\to\project`
4. Install libraries: `pip install opencv-python numpy`
5. Run detection: `python yolo.py --image-path="test_image.jpg"`
6. Check output: Look for `output_test_image.jpg`

---

## Need Help?

- Make sure all prerequisites are installed
- Check that file paths are correct
- Verify model files exist in `yolov3-coco` folder
- Try the test images provided first before using your own
- Read error messages carefully - they often tell you what's wrong

---

## Additional Resources

- **YOLOv3 Paper**: [arXiv Link](https://arxiv.org/abs/1804.02767)
- **OpenCV Documentation**: [opencv.org](https://docs.opencv.org/)
- **Python Basics**: [python.org/about/gettingstarted](https://www.python.org/about/gettingstarted/)

---

## License

This project is distributed under the MIT License. See LICENSE file for details.

---

**Happy Object Detecting!**

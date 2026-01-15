# YOLOv3 Object Detection - Technical Documentation

## University Project - Complete Technical Analysis

---

## Table of Contents

1. [Introduction to Object Detection](#1-introduction-to-object-detection)
2. [YOLO Architecture Evolution](#2-yolo-architecture-evolution)
3. [YOLOv3 Architecture Deep Dive](#3-yolov3-architecture-deep-dive)
4. [How YOLOv3 Works - Step by Step](#4-how-yolov3-works---step-by-step)
5. [Network Architecture Details](#5-network-architecture-details)
6. [Training Process](#6-training-process)
7. [Datasets and Annotations](#7-datasets-and-annotations)
8. [Weights and Parameters](#8-weights-and-parameters)
9. [Loss Function](#9-loss-function)
10. [Anchor Boxes](#10-anchor-boxes)
11. [Non-Maximum Suppression (NMS)](#11-non-maximum-suppression-nms)
12. [Confidence Scores and Class Predictions](#12-confidence-scores-and-class-predictions)
13. [Performance Metrics](#13-performance-metrics)
14. [Implementation in This Project](#14-implementation-in-this-project)
15. [Advantages and Limitations](#15-advantages-and-limitations)
16. [Mathematical Formulations](#16-mathematical-formulations)
17. [References and Citations](#17-references-and-citations)

---

## 1. Introduction to Object Detection

### 1.1 What is Object Detection?

Object detection is a computer vision task that involves:
- **Classification**: What is the object? (e.g., person, car, dog)
- **Localization**: Where is the object? (bounding box coordinates)

Unlike simple image classification (which only identifies what's in an image), object detection must:
1. Identify multiple objects in a single image
2. Determine the location of each object
3. Draw bounding boxes around them
4. Assign confidence scores to each detection

### 1.2 Traditional Approaches vs. Modern Deep Learning

**Traditional Methods (Pre-2012):**
- Hand-crafted features (SIFT, HOG, SURF)
- Sliding window approaches
- Support Vector Machines (SVM)
- Slow and less accurate

**Modern Deep Learning Methods (Post-2012):**
- Convolutional Neural Networks (CNNs)
- Automatic feature learning
- End-to-end training
- Significantly faster and more accurate

### 1.3 Two Main Approaches in Modern Object Detection

**1. Two-Stage Detectors** (e.g., R-CNN, Fast R-CNN, Faster R-CNN):
- Stage 1: Generate region proposals (potential object locations)
- Stage 2: Classify each region and refine bounding boxes
- More accurate but slower

**2. One-Stage Detectors** (e.g., YOLO, SSD):
- Single pass through the network
- Predict class probabilities and bounding boxes simultaneously
- Faster but traditionally less accurate (YOLOv3 bridges this gap)

---

## 2. YOLO Architecture Evolution

### 2.1 YOLO v1 (2015)

**Key Innovation:** Treat object detection as a regression problem

**Characteristics:**
- Divides image into S×S grid (7×7)
- Each grid cell predicts B bounding boxes (2)
- Very fast (45 FPS) but struggled with small objects
- Lower accuracy compared to two-stage detectors

**Limitations:**
- Only 2 bounding boxes per grid cell
- Struggled with overlapping objects
- Poor at detecting small objects in groups

### 2.2 YOLO v2 / YOLO9000 (2016)

**Improvements:**
- Batch normalization
- High-resolution classifier (448×448)
- Anchor boxes (borrowed from Faster R-CNN)
- Dimension clusters for better anchor selection
- Multi-scale training
- Fine-grained features
- Could detect 9000+ object classes (hence "YOLO9000")

**Results:**
- Better accuracy (mAP improved)
- Maintained real-time speed
- Better at detecting small objects

### 2.3 YOLO v3 (2018) - Current Implementation

**Major Improvements:**
- Multi-scale predictions (3 different scales)
- Better backbone network (Darknet-53)
- Independent logistic classifiers (replaced softmax)
- Feature Pyramid Network (FPN) concept
- Residual connections

**Results:**
- Comparable accuracy to two-stage detectors
- Still maintains real-time performance
- Better at detecting objects of varying sizes

---

## 3. YOLOv3 Architecture Deep Dive

### 3.1 Overall Architecture

```
Input Image (416×416×3)
         ↓
    Darknet-53 Backbone (Feature Extractor)
         ↓
    Feature Pyramid Network
         ↓
    Three Detection Scales
    ↓         ↓         ↓
  13×13    26×26    52×52
   (Large  (Medium  (Small
   objects) objects) objects)
         ↓
    Bounding Box Predictions + Class Probabilities
         ↓
    Non-Maximum Suppression
         ↓
    Final Detections
```

### 3.2 Darknet-53 Backbone

**Purpose:** Extract meaningful features from input images

**Architecture:**
- 53 convolutional layers (hence the name)
- Uses residual connections (like ResNet)
- No fully connected layers
- Uses successive 3×3 and 1×1 convolutional layers

**Layer Breakdown:**
```
1. Initial Conv Layer: 3×3, 32 filters
2. Downsampling: 3×3, 64 filters, stride 2
3. Residual Blocks: 1× (1×1, 3×3 Conv)
4. Downsampling: 3×3, 128 filters, stride 2
5. Residual Blocks: 2× (1×1, 3×3 Conv)
6. Downsampling: 3×3, 256 filters, stride 2
7. Residual Blocks: 8× (1×1, 3×3 Conv)
8. Downsampling: 3×3, 512 filters, stride 2
9. Residual Blocks: 8× (1×1, 3×3 Conv)
10. Downsampling: 3×3, 1024 filters, stride 2
11. Residual Blocks: 4× (1×1, 3×3 Conv)
```

**Why Residual Connections?**
- Solve vanishing gradient problem
- Allow training very deep networks
- Enable gradient flow through the network
- Formula: Output = F(x) + x

### 3.3 Multi-Scale Detection

**Three Detection Layers:**

**Scale 1: 13×13 Grid**
- Detects large objects
- Receptive field covers more of the image
- Each cell: 416÷13 = 32 pixels

**Scale 2: 26×26 Grid**
- Detects medium-sized objects
- Upsampled from previous layer and concatenated
- Each cell: 416÷26 = 16 pixels

**Scale 3: 52×52 Grid**
- Detects small objects
- Finest resolution
- Each cell: 416÷52 = 8 pixels

**Why Multiple Scales?**
- Small objects need fine-grained features (52×52)
- Large objects need coarse, semantic features (13×13)
- Handles objects of varying sizes effectively

### 3.4 Feature Pyramid Network (FPN)

**Concept:**
- Combines low-level (spatial) and high-level (semantic) features
- Upsampling and concatenation of feature maps
- Provides rich multi-scale feature representations

**Process:**
1. Forward pass through Darknet-53
2. Take feature maps from different depths
3. Upsample deeper features
4. Concatenate with shallower features (element-wise addition)
5. Apply convolutions for predictions

---

## 4. How YOLOv3 Works - Step by Step

### Step 1: Image Input and Preprocessing

**Input Processing:**
```python
# Original image of any size (e.g., 1920×1080)
# Resize to 416×416 (or 608×608, 320×320)
# Normalize pixel values to [0, 1]
blob = cv.dnn.blobFromImage(img, 1/255.0, (416, 416), swapRB=True, crop=False)
```

**Parameters:**
- `scalefactor=1/255.0`: Normalize pixel values
- `size=(416, 416)`: Network input size
- `swapRB=True`: Convert BGR to RGB
- `crop=False`: Resize without cropping

### Step 2: Forward Pass Through Darknet-53

**Feature Extraction:**
- Convolutional layers extract hierarchical features
- Early layers: edges, textures, colors
- Middle layers: parts of objects
- Deep layers: semantic, abstract features

**Output:** Feature maps at different scales

### Step 3: Detection at Three Scales

**For each scale (13×13, 26×26, 52×52):**

Each grid cell predicts **3 anchor boxes**, and for each anchor box:
- 4 bounding box coordinates (tx, ty, tw, th)
- 1 objectness score (is there an object?)
- 80 class probabilities (COCO dataset)

**Total Predictions Per Image:**
```
13×13×3 = 507 boxes (large objects)
26×26×3 = 2028 boxes (medium objects)
52×52×3 = 8112 boxes (small objects)
-----------------------------------------
Total = 10,647 bounding box predictions
```

### Step 4: Bounding Box Calculation

**Raw Network Output:**
- (tx, ty): Center offset
- (tw, th): Width and height offset
- to: Objectness score
- (c1, c2, ..., c80): Class scores

**Actual Bounding Box Coordinates:**
```
bx = σ(tx) + cx
by = σ(ty) + cy
bw = pw × e^(tw)
bh = ph × e^(th)
```

Where:
- σ = sigmoid function (constrains output to 0-1)
- (cx, cy) = grid cell top-left corner
- (pw, ph) = anchor box dimensions

### Step 5: Objectness Score

**Purpose:** Probability that a bounding box contains an object

**Calculation:**
```
objectness_score = σ(to)
```

**Interpretation:**
- Score > threshold (e.g., 0.5) → consider this box
- Score < threshold → discard this box

### Step 6: Class Predictions

**For each bounding box:**
- 80 independent logistic classifiers (one per class)
- Uses sigmoid, NOT softmax
- Allows multi-label classification (an object can be "person" and "skier")

**Class Probability:**
```
P(class_i | object) = σ(class_score_i)
```

**Final Class Confidence:**
```
confidence = objectness_score × P(class_i | object)
```

### Step 7: Non-Maximum Suppression (NMS)

**Problem:** Multiple boxes detect the same object

**Solution:** Keep the best box, suppress others

**Algorithm:**
1. Sort all boxes by confidence score (descending)
2. Take the box with highest confidence
3. Calculate IoU (Intersection over Union) with all other boxes
4. Remove boxes with IoU > threshold (typically 0.3-0.5)
5. Repeat for remaining boxes

### Step 8: Final Output

**Result:**
- Filtered list of bounding boxes
- Each box contains:
  - (x, y, w, h): Bounding box coordinates
  - Class label: "person", "car", etc.
  - Confidence score: 0.0 to 1.0

---

## 5. Network Architecture Details

### 5.1 Configuration File (yolov3.cfg)

**Key Sections:**

**[net] Section:**
```ini
[net]
batch=64          # Number of images per batch during training
subdivisions=16   # Divide batch into smaller mini-batches
width=416         # Input image width
height=416        # Input image height
channels=3        # RGB channels
momentum=0.9      # Optimizer momentum
decay=0.0005      # Weight decay (L2 regularization)
learning_rate=0.001
```

**[convolutional] Layers:**
```ini
[convolutional]
filters=32        # Number of output filters
size=3            # Kernel size (3×3)
stride=1          # Stride
pad=1             # Padding
activation=leaky  # Activation function
```

**[route] Layers:**
- Concatenate or bring feature maps from previous layers
- Used for skip connections and FPN

**[shortcut] Layers:**
- Residual connections
- Add feature maps element-wise

**[yolo] Detection Layers:**
```ini
[yolo]
mask = 6,7,8      # Which anchors to use
anchors = 10,13, 16,30, 33,23, 30,61, 62,45, 59,119, 116,90, 156,198, 373,326
classes=80        # Number of classes
num=9             # Total number of anchors
ignore_thresh=0.7
truth_thresh=1
```

### 5.2 Activation Functions

**Leaky ReLU (Primary Activation):**
```
f(x) = {
  x       if x > 0
  0.1x    if x ≤ 0
}
```

**Benefits:**
- Avoids "dying ReLU" problem
- Allows small negative gradients
- Helps with gradient flow

**Sigmoid (For Objectness and Classes):**
```
σ(x) = 1 / (1 + e^(-x))
```

**Benefits:**
- Outputs bounded between 0 and 1
- Interpretable as probabilities

### 5.3 Batch Normalization

**Purpose:**
- Normalize activations in each layer
- Reduces internal covariate shift
- Allows higher learning rates
- Acts as regularization

**Formula:**
```
BN(x) = γ × (x - μ) / √(σ² + ε) + β
```

Where:
- μ = batch mean
- σ² = batch variance
- γ, β = learnable parameters
- ε = small constant for numerical stability

---

## 6. Training Process

### 6.1 Training Pipeline

**General Training Steps:**

1. **Data Preparation:**
   - Collect and annotate images
   - Split into train/validation/test sets
   - Apply data augmentation

2. **Initialize Network:**
   - Load pretrained weights (Darknet-53 on ImageNet)
   - Or start from scratch (much longer training)

3. **Forward Pass:**
   - Feed batch of images through network
   - Generate predictions

4. **Calculate Loss:**
   - Compare predictions with ground truth
   - Compute multi-part loss function

5. **Backward Pass:**
   - Calculate gradients using backpropagation
   - Update weights using optimizer (SGD, Adam)

6. **Iterate:**
   - Repeat for many epochs until convergence

### 6.2 Original YOLOv3 Training (By Authors)

**Hardware:**
- Multiple GPUs (typically 4-8 Tesla V100s)
- Training time: Several days to weeks

**Hyperparameters:**
- Learning rate: 0.001 (with learning rate scheduling)
- Momentum: 0.9
- Weight decay: 0.0005
- Batch size: 64
- Epochs: ~500,000 iterations

**Learning Rate Schedule:**
- Initial: 0.001
- Burn-in period: 1000 iterations (gradual increase)
- Decrease at 400,000 and 450,000 iterations
- Final: 0.0001

**Data Augmentation:**
- Random crops
- Random horizontal flips
- HSV color space adjustments (hue, saturation, value)
- Random scaling
- Random translations

### 6.3 Transfer Learning (Common Practice)

**Why Use Pretrained Weights?**
- Training from scratch requires:
  - Massive dataset
  - Expensive computational resources
  - Long training time (weeks/months)

**Transfer Learning Approach:**
1. Use Darknet-53 pretrained on ImageNet (classification)
2. Fine-tune on object detection task
3. Much faster (hours to days instead of weeks)
4. Works well even with smaller datasets

---

## 7. Datasets and Annotations

### 7.1 COCO Dataset (Used in This Project)

**Microsoft COCO (Common Objects in Context):**

**Statistics:**
- 330,000+ images
- 80 object categories
- 1.5 million object instances
- 5 captions per image
- 250,000+ people with keypoints

**80 Object Classes:**
```
person, bicycle, car, motorcycle, airplane, bus, train, truck, boat,
traffic light, fire hydrant, stop sign, parking meter, bench, bird,
cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack,
umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball,
kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket,
bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich,
orange, broccoli, carrot, hot dog, pizza, donut, cake, chair, couch,
potted plant, bed, dining table, toilet, TV, laptop, mouse, remote, keyboard,
cell phone, microwave, oven, toaster, sink, refrigerator, book, clock,
vase, scissors, teddy bear, hair drier, toothbrush
```

### 7.2 Annotation Format

**COCO JSON Format:**
```json
{
  "images": [
    {
      "id": 1,
      "file_name": "image1.jpg",
      "width": 640,
      "height": 480
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [x, y, width, height],
      "area": 5000,
      "iscrowd": 0
    }
  ],
  "categories": [
    {
      "id": 1,
      "name": "person",
      "supercategory": "person"
    }
  ]
}
```

**YOLO Format (Alternative):**
```
<class_id> <x_center> <y_center> <width> <height>
```
All values normalized to [0, 1]

**Example:**
```
0 0.5 0.5 0.3 0.4
```
Means: class 0 (person), centered at (0.5, 0.5), 30% width, 40% height

### 7.3 Other Popular Datasets

**Pascal VOC:**
- 20 object classes
- ~11,000 images
- Older but still used for benchmarking

**ImageNet:**
- 1000 classes
- 1.2 million training images
- Used for pretraining backbone networks

**Open Images:**
- 9 million images
- 600 object categories
- Largest public dataset

---

## 8. Weights and Parameters

### 8.1 What Are Weights?

**Neural Network Weights:**
- Learnable parameters of the network
- Stored as floating-point numbers
- Represent the "knowledge" learned during training
- Located in convolutional filters and bias terms

**In Convolutional Layers:**
```
Number of Parameters = (kernel_size × kernel_size × input_channels + 1) × num_filters

Example: 3×3 conv, 32 input channels, 64 output filters
Parameters = (3 × 3 × 32 + 1) × 64 = 18,496
```

### 8.2 YOLOv3 Weights File

**File: yolov3.weights (248 MB)**

**Contents:**
- All convolutional layer weights
- Batch normalization parameters (mean, variance, gamma, beta)
- Bias terms

**Structure:**
```
Header (20 bytes):
- Major version number
- Minor version number
- Subversion number
- Images seen during training

Body:
- Sequential storage of all layer parameters
- Float32 format
- Organized layer by layer
```

**Total Parameters:**
- Approximately 62 million parameters
- Size: 62M × 4 bytes = 248 MB

### 8.3 Loading Weights in OpenCV

```python
net = cv.dnn.readNetFromDarknet(config_path, weights_path)
```

**What Happens:**
1. Parse configuration file (.cfg)
2. Build network architecture
3. Load weights from .weights file
4. Assign weights to corresponding layers
5. Network ready for inference

### 8.4 Weight Initialization (During Training)

**Common Methods:**

**Xavier/Glorot Initialization:**
```
W ~ N(0, √(2 / (n_in + n_out)))
```

**He Initialization (Better for ReLU):**
```
W ~ N(0, √(2 / n_in))
```

Where:
- n_in = number of input units
- n_out = number of output units
- N = Normal distribution

---

## 9. Loss Function

### 9.1 Multi-Part Loss Function

YOLOv3 uses a complex loss function with multiple components:

**1. Bounding Box Coordinate Loss (Localization):**
```
L_box = λ_coord × Σ(i=0 to S²) Σ(j=0 to B) 𝟙_obj^(ij) [(x_i - x̂_i)² + (y_i - ŷ_i)²]
      + λ_coord × Σ(i=0 to S²) Σ(j=0 to B) 𝟙_obj^(ij) [(w_i - ŵ_i)² + (h_i - ĥ_i)²]
```

**2. Objectness Loss (Confidence):**
```
L_obj = Σ(i=0 to S²) Σ(j=0 to B) 𝟙_obj^(ij) [C_i - Ĉ_i]²
      + λ_noobj × Σ(i=0 to S²) Σ(j=0 to B) 𝟙_noobj^(ij) [C_i - Ĉ_i]²
```

**3. Classification Loss:**
```
L_class = Σ(i=0 to S²) 𝟙_obj^(i) Σ(c ∈ classes) [p_i(c) - p̂_i(c)]²
```

**Total Loss:**
```
L_total = L_box + L_obj + L_class
```

**Components Explained:**

- **𝟙_obj^(ij)**: Indicator function (1 if object exists in cell i, box j; 0 otherwise)
- **𝟙_noobj^(ij)**: Indicator function (1 if no object in cell i, box j)
- **λ_coord**: Weight for coordinate loss (typically 5)
- **λ_noobj**: Weight for no-object loss (typically 0.5)
- **(x, y, w, h)**: Ground truth bounding box
- **(x̂, ŷ, ŵ, ĥ)**: Predicted bounding box
- **C**: Ground truth confidence
- **Ĉ**: Predicted confidence
- **p(c)**: Ground truth class probability
- **p̂(c)**: Predicted class probability

### 9.2 Why Multiple Loss Components?

**Coordinate Loss:**
- Ensures bounding boxes are accurately positioned
- Higher weight (λ_coord) because spatial accuracy is crucial

**Objectness Loss:**
- Two parts: object present vs. object absent
- Lower weight for no-object (λ_noobj) because most boxes don't contain objects (class imbalance)

**Classification Loss:**
- Ensures correct object class is predicted
- Only computed for cells that contain objects

### 9.3 Binary Cross-Entropy Loss

**For objectness and class predictions:**
```
BCE = -[y × log(ŷ) + (1-y) × log(1-ŷ)]
```

**Used because:**
- YOLOv3 uses independent logistic classifiers
- Allows multi-label classification
- More flexible than softmax

---

## 10. Anchor Boxes

### 10.1 What Are Anchor Boxes?

**Concept:**
- Predefined bounding box shapes
- Template boxes that the network refines
- Help the network learn better

**Why Needed?**
- Objects have different aspect ratios (tall, wide, square)
- Predicting arbitrary boxes from scratch is difficult
- Anchors provide good starting points

### 10.2 YOLOv3 Anchor Boxes

**Nine Anchor Boxes (3 per scale):**

```
Small Objects (52×52):
- (10, 13)
- (16, 30)
- (33, 23)

Medium Objects (26×26):
- (30, 61)
- (62, 45)
- (59, 119)

Large Objects (13×13):
- (116, 90)
- (156, 198)
- (373, 326)
```

**Units:** Pixels in the 416×416 input space

### 10.3 How Anchors Are Used

**Prediction Process:**
1. Network predicts offsets (tx, ty, tw, th)
2. These offsets are applied to anchor boxes
3. Final bounding box is computed

**Formulas:**
```
bx = σ(tx) + cx
by = σ(ty) + cy
bw = pw × e^(tw)
bh = ph × e^(th)
```

Where:
- (pw, ph) = anchor width and height
- (cx, cy) = grid cell coordinates

### 10.4 K-Means Clustering for Anchors

**How Original Anchors Were Determined:**

1. **Collect ground truth boxes** from training dataset
2. **Run K-means clustering** (K=9) on box dimensions
3. **Use custom distance metric:**
   ```
   d(box, centroid) = 1 - IoU(box, centroid)
   ```
4. **Result:** 9 clusters representing common object shapes

**Why This Approach?**
- Data-driven: anchors match actual object distributions
- Better than arbitrary choices
- Improves convergence during training

---

## 11. Non-Maximum Suppression (NMS)

### 11.1 The Multiple Detection Problem

**Issue:**
- Network predicts 10,647 boxes per image
- Many boxes overlap and detect the same object
- Need to filter to keep only the best boxes

### 11.2 Intersection over Union (IoU)

**Definition:**
```
IoU = Area of Overlap / Area of Union
```

**Visual:**
```
Box A: ████████
Box B:     ████████
Overlap:   ████
Union:  ████████████

IoU = 4 / 12 = 0.33
```

**Interpretation:**
- IoU = 0: No overlap
- IoU = 1: Perfect overlap
- IoU > 0.5: Significant overlap (likely same object)

### 11.3 NMS Algorithm

**Input:**
- List of bounding boxes
- Confidence scores for each box
- IoU threshold (e.g., 0.3)

**Algorithm:**
```python
def non_max_suppression(boxes, confidences, threshold):
    # Sort boxes by confidence (descending)
    sorted_indices = sort_by_confidence(confidences, descending=True)

    keep_boxes = []

    while sorted_indices is not empty:
        # Pick the box with highest confidence
        best_box = boxes[sorted_indices[0]]
        keep_boxes.append(best_box)

        # Remove the picked box from list
        sorted_indices.remove(0)

        # Calculate IoU with remaining boxes
        for i in sorted_indices:
            iou = calculate_iou(best_box, boxes[i])

            # Remove boxes with high IoU (overlapping)
            if iou > threshold:
                sorted_indices.remove(i)

    return keep_boxes
```

**Result:** One box per object (the one with highest confidence)

### 11.4 NMS Threshold Selection

**Typical Values:** 0.3 - 0.5

**Trade-offs:**
- **Low threshold (0.3):**
  - More aggressive suppression
  - Fewer boxes remain
  - Risk: might suppress nearby objects

- **High threshold (0.5):**
  - Less aggressive suppression
  - More boxes remain
  - Risk: might keep duplicate detections

### 11.5 Implementation in This Project

```python
# From yolo.py line 89
idxs = cv.dnn.NMSBoxes(boxes, confidences, FLAGS.confidence, FLAGS.threshold)
```

**Parameters:**
- `boxes`: List of bounding boxes
- `confidences`: Confidence scores
- `FLAGS.confidence`: Minimum confidence (e.g., 0.5)
- `FLAGS.threshold`: NMS IoU threshold (e.g., 0.3)

---

## 12. Confidence Scores and Class Predictions

### 12.1 Confidence Score Breakdown

**Two Components:**

1. **Objectness Score (P_obj):**
   - Probability that a box contains any object
   - Range: [0, 1]
   - Calculated using sigmoid activation

2. **Class Probability (P_class|obj):**
   - Probability of specific class given an object exists
   - Range: [0, 1]
   - 80 independent probabilities (COCO)

**Final Confidence:**
```
Confidence(class_i) = P_obj × P(class_i | obj)
```

**Example:**
```
Objectness: 0.95 (95% confident a box contains an object)
P(person|obj): 0.89 (89% confident it's a person)
Final Confidence: 0.95 × 0.89 = 0.8455 (84.55%)
```

### 12.2 Multi-Label Classification

**Key Difference from YOLOv2:**
- YOLOv2: Used softmax (mutually exclusive classes)
- YOLOv3: Uses independent logistic classifiers

**Advantage:**
- An object can have multiple labels
- Example: "person" and "skier"
- More flexible for complex scenes

**Mathematical:**
```
P(class_i) = σ(class_score_i) = 1 / (1 + e^(-class_score_i))
```

Each class probability is independent.

### 12.3 Confidence Threshold

**Purpose:** Filter out low-confidence predictions

**Typical Values:** 0.5 - 0.7

**In Code:**
```python
# From yolo_utils.py line 48
if confidence > tconf:
    # Keep this detection
    boxes.append([x, y, w, h])
    confidences.append(float(confidence))
```

**Trade-offs:**
- **Low threshold (0.3):**
  - More detections
  - Higher recall (fewer missed objects)
  - More false positives

- **High threshold (0.7):**
  - Fewer detections
  - Higher precision (fewer false alarms)
  - More missed objects (lower recall)

---

## 13. Performance Metrics

### 13.1 Mean Average Precision (mAP)

**Primary Metric for Object Detection:**

**Steps to Calculate:**

1. **Calculate Precision and Recall:**
   ```
   Precision = TP / (TP + FP)
   Recall = TP / (TP + FN)
   ```

   Where:
   - TP = True Positives (correct detections)
   - FP = False Positives (incorrect detections)
   - FN = False Negatives (missed objects)

2. **Draw Precision-Recall Curve:**
   - Plot precision vs. recall
   - One curve per class

3. **Calculate Average Precision (AP):**
   - Area under the Precision-Recall curve
   - One AP value per class

4. **Calculate Mean Average Precision:**
   ```
   mAP = (1/N) × Σ(AP_i)
   ```
   Where N = number of classes

**YOLOv3 Performance on COCO:**
- mAP@0.5: 57.9%
- mAP@[0.5:0.95]: 33.0%

**Notation Explained:**
- mAP@0.5: IoU threshold of 0.5 for true positive
- mAP@[0.5:0.95]: Average over IoU thresholds from 0.5 to 0.95

### 13.2 Frames Per Second (FPS)

**Measures Real-Time Performance:**

**YOLOv3 Speed:**
- GPU (Tesla V100): ~60 FPS
- GPU (GTX 1080 Ti): ~35 FPS
- CPU: ~0.5 FPS (very slow)

**Input Size Impact:**
- 320×320: Fastest, lower accuracy
- 416×416: Balanced (default)
- 608×608: Slowest, higher accuracy

### 13.3 Comparison with Other Detectors

| Model | mAP@0.5 | FPS | Speed |
|-------|---------|-----|-------|
| Faster R-CNN | 73.2% | 7 | Slow |
| RetinaNet | 57.5% | 5 | Slow |
| YOLOv3-320 | 51.5% | 140 | Very Fast |
| YOLOv3-416 | 57.9% | 60 | Fast |
| YOLOv3-608 | 61.1% | 30 | Medium |

**Key Insights:**
- YOLOv3 offers best speed-accuracy trade-off
- Suitable for real-time applications
- Comparable accuracy to slower detectors

### 13.4 Other Metrics

**Recall:**
```
Recall = TP / (TP + FN)
```
Percentage of ground truth objects detected.

**Precision:**
```
Precision = TP / (TP + FP)
```
Percentage of detections that are correct.

**F1 Score:**
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
Harmonic mean of precision and recall.

---

## 14. Implementation in This Project

### 14.1 Code Structure Analysis

**Main Files:**

**1. yolo.py** (Main Script):
- Argument parsing
- Model loading
- Input handling (image/video/webcam)
- Inference execution
- Output generation

**2. yolo_utils.py** (Helper Functions):
- `infer_image()`: Performs detection on single image
- `generate_boxes_confidences_classids()`: Extracts predictions
- `draw_labels_and_boxes()`: Visualizes results
- `show_image()`: Saves output

### 14.2 Inference Pipeline in Code

**Step-by-Step Execution:**

**1. Load Model (yolo.py:88):**
```python
net = cv.dnn.readNetFromDarknet(FLAGS.config, FLAGS.weights)
```

**2. Get Output Layers (yolo.py:91-97):**
```python
layer_names = net.getLayerNames()
unconnected = net.getUnconnectedOutLayers()
# Get final output layer names
```

**3. Read Input (yolo.py:108):**
```python
img = cv.imread(FLAGS.image_path)
height, width = img.shape[:2]
```

**4. Create Blob (yolo_utils.py:70-71):**
```python
blob = cv.dnn.blobFromImage(img, 1/255.0, (416, 416),
                            swapRB=True, crop=False)
```

**5. Forward Pass (yolo_utils.py:74-79):**
```python
net.setInput(blob)
start = time.time()
outs = net.forward(layer_names)
end = time.time()
```

**6. Process Outputs (yolo_utils.py:32-63):**
```python
def generate_boxes_confidences_classids(outs, height, width, tconf):
    boxes = []
    confidences = []
    classids = []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            classid = np.argmax(scores)
            confidence = scores[classid]

            if confidence > tconf:
                # Extract box coordinates
                box = detection[0:4] * np.array([width, height, width, height])
                centerX, centerY, bwidth, bheight = box.astype('int')

                # Calculate top-left corner
                x = int(centerX - (bwidth / 2))
                y = int(centerY - (bheight / 2))

                boxes.append([x, y, int(bwidth), int(bheight)])
                confidences.append(float(confidence))
                classids.append(classid)

    return boxes, confidences, classids
```

**7. Apply NMS (yolo_utils.py:89):**
```python
idxs = cv.dnn.NMSBoxes(boxes, confidences, FLAGS.confidence, FLAGS.threshold)
```

**8. Draw Results (yolo_utils.py:13-29):**
```python
def draw_labels_and_boxes(img, boxes, confidences, classids, idxs, colors, labels):
    if len(idxs) > 0:
        for i in idxs.flatten():
            x, y = boxes[i][0], boxes[i][1]
            w, h = boxes[i][2], boxes[i][3]

            color = [int(c) for c in colors[classids[i]]]
            cv.rectangle(img, (x, y), (x+w, y+h), color, 2)
            text = "{}: {:4f}".format(labels[classids[i]], confidences[i])
            cv.putText(img, text, (x, y-5), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return img
```

**9. Save Output (yolo_utils.py:8-11):**
```python
def show_image(img, output_path='output.jpg'):
    cv.imwrite(output_path, img)
    print(f"[INFO] Detection result saved to: {output_path}")
```

### 14.3 Key OpenCV DNN Functions

**cv.dnn.readNetFromDarknet():**
- Loads Darknet model (cfg + weights)
- Returns net object

**cv.dnn.blobFromImage():**
- Converts image to 4D blob
- Performs preprocessing (normalization, resizing)
- Output shape: [1, 3, 416, 416]

**net.forward():**
- Performs forward pass through network
- Returns output from specified layers
- Main computation happens here

**cv.dnn.NMSBoxes():**
- OpenCV implementation of NMS
- Efficiently filters overlapping boxes
- Returns indices of boxes to keep

### 14.4 Output Format

**Detection Result Structure:**
```python
boxes = [[x1, y1, w1, h1], [x2, y2, w2, h2], ...]
confidences = [0.95, 0.87, ...]
classids = [0, 2, ...]  # Indices into labels list
idxs = [0, 2, ...]  # Indices of boxes that passed NMS
```

**Labels File (coco-labels):**
```
person
bicycle
car
...
```
Line number = class ID

---

## 15. Advantages and Limitations

### 15.1 Advantages of YOLOv3

**1. Speed:**
- Real-time performance (30-60 FPS on GPU)
- Suitable for video and webcam applications
- Single forward pass

**2. Global Reasoning:**
- Sees entire image during processing
- Better understanding of context
- Fewer background false positives

**3. Multi-Scale Detection:**
- Effective at detecting objects of various sizes
- Three detection scales (13×13, 26×26, 52×52)

**4. End-to-End Training:**
- Simple pipeline
- Direct optimization of detection performance
- No complex post-processing

**5. Generalization:**
- Works well on diverse object types
- Trained on 80 COCO classes
- Transfer learning for custom datasets

**6. Open Source:**
- Code and weights publicly available
- Easy to implement and modify
- Large community support

### 15.2 Limitations of YOLOv3

**1. Small Object Detection:**
- Still struggles with very small objects
- Groups of small objects close together
- Example: flock of birds, crowd of people

**2. Aspect Ratio Sensitivity:**
- Objects with unusual aspect ratios
- Anchors may not match all object shapes
- Can be mitigated with custom anchor boxes

**3. Spatial Constraints:**
- Grid-based approach limits nearby object detection
- One object per grid cell per anchor
- Issues with densely packed scenes

**4. Localization Precision:**
- Bounding box accuracy lower than two-stage detectors
- Trade-off between speed and precision
- IoU typically around 0.5-0.7

**5. Hardware Requirements:**
- Requires GPU for real-time performance
- CPU inference is very slow (~0.5 FPS)
- Large model size (248 MB)

**6. Class Imbalance:**
- COCO dataset has imbalanced classes
- Some classes well-represented, others rare
- Affects performance on underrepresented classes

### 15.3 When to Use YOLOv3

**Good Use Cases:**
- Real-time video analysis
- Autonomous vehicles
- Surveillance systems
- Sports analytics
- Retail analytics
- Robotics
- Interactive applications

**Not Ideal For:**
- Medical imaging (requires higher precision)
- Satellite imagery (very small objects)
- High-accuracy applications where speed isn't critical
- Low-power edge devices (use lighter models like YOLO-Nano)

---

## 16. Mathematical Formulations

### 16.1 Bounding Box Predictions

**Network Raw Outputs:**
```
tx, ty, tw, th, to, c1, c2, ..., c80
```

**Bounding Box Coordinates:**
```
bx = σ(tx) + cx
by = σ(ty) + cy
bw = pw · e^(tw)
bh = ph · e^(th)
```

Where:
- (bx, by): Box center coordinates
- (bw, bh): Box width and height
- σ: Sigmoid function
- (cx, cy): Top-left corner of grid cell
- (pw, ph): Anchor box dimensions

**Objectness Score:**
```
P(object) = σ(to)
```

**Class Probabilities:**
```
P(class_i | object) = σ(ci)  for i = 1 to 80
```

### 16.2 Intersection over Union (IoU)

**Definition:**
```
IoU(A, B) = Area(A ∩ B) / Area(A ∪ B)
```

**Calculation:**
```
x1_inter = max(x1_A, x1_B)
y1_inter = max(y1_A, y1_B)
x2_inter = min(x2_A, x2_B)
y2_inter = min(y2_A, y2_B)

width_inter = max(0, x2_inter - x1_inter)
height_inter = max(0, y2_inter - y1_inter)

area_inter = width_inter × height_inter
area_A = (x2_A - x1_A) × (y2_A - y1_A)
area_B = (x2_B - x1_B) × (y2_B - y1_B)
area_union = area_A + area_B - area_inter

IoU = area_inter / area_union
```

### 16.3 Loss Function Components

**Coordinate Loss:**
```
L_coord = λ_coord Σ_i=0^(S²) Σ_j=0^B 𝟙_obj^ij [(xi - x̂i)² + (yi - ŷi)² + (√wi - √ŵi)² + (√hi - √ĥi)²]
```

**Objectness Loss:**
```
L_conf = Σ_i=0^(S²) Σ_j=0^B [𝟙_obj^ij (Ci - Ĉi)² + λ_noobj 𝟙_noobj^ij (Ci - Ĉi)²]
```

**Classification Loss (Binary Cross-Entropy):**
```
L_class = -Σ_i=0^(S²) 𝟙_obj^i Σ_c∈classes [pi(c) log(p̂i(c)) + (1-pi(c)) log(1-p̂i(c))]
```

**Total Loss:**
```
L = L_coord + L_conf + L_class
```

### 16.4 Activation Functions

**Sigmoid:**
```
σ(x) = 1 / (1 + e^(-x))

Derivative: σ'(x) = σ(x) × (1 - σ(x))
```

**Leaky ReLU:**
```
f(x) = {
  x        if x > 0
  αx       if x ≤ 0
}
where α = 0.1

Derivative: f'(x) = {
  1        if x > 0
  α        if x ≤ 0
}
```

### 16.5 Batch Normalization

**Forward Pass:**
```
μ_B = (1/m) Σ_i=1^m xi        # Batch mean
σ²_B = (1/m) Σ_i=1^m (xi - μ_B)²  # Batch variance
x̂i = (xi - μ_B) / √(σ²_B + ε)    # Normalize
yi = γ × x̂i + β                # Scale and shift
```

**Inference (Using Moving Averages):**
```
x̂ = (x - μ_moving) / √(σ²_moving + ε)
y = γ × x̂ + β
```

---

## 17. References and Citations

### 17.1 Original Papers

**YOLOv3:**
```
Redmon, J., & Farhadi, A. (2018).
YOLOv3: An Incremental Improvement.
arXiv preprint arXiv:1804.02767.
```

**YOLOv2 / YOLO9000:**
```
Redmon, J., & Farhadi, A. (2017).
YOLO9000: Better, Faster, Stronger.
IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2017.
```

**Original YOLO:**
```
Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016).
You Only Look Once: Unified, Real-Time Object Detection.
IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016.
```

### 17.2 Related Work

**ResNet (Residual Networks):**
```
He, K., Zhang, X., Ren, S., & Sun, J. (2016).
Deep Residual Learning for Image Recognition.
IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016.
```

**Feature Pyramid Networks:**
```
Lin, T. Y., Dollár, P., Girshick, R., He, K., Hariharan, B., & Belongie, S. (2017).
Feature Pyramid Networks for Object Detection.
IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2017.
```

**COCO Dataset:**
```
Lin, T. Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., ... & Zitnick, C. L. (2014).
Microsoft COCO: Common Objects in Context.
European Conference on Computer Vision (ECCV), 2014.
```

### 17.3 Implementation Resources

**Official Darknet Implementation:**
- GitHub: https://github.com/pjreddie/darknet
- Website: https://pjreddie.com/darknet/yolo/

**OpenCV DNN Module:**
- Documentation: https://docs.opencv.org/master/d2/d58/tutorial_table_of_content_dnn.html
- GitHub: https://github.com/opencv/opencv

**PyImageSearch Tutorial:**
- https://www.pyimagesearch.com/2018/11/12/yolo-object-detection-with-opencv/

### 17.4 Further Reading

**Books:**
1. "Deep Learning" by Goodfellow, Bengio, and Courville
2. "Computer Vision: Algorithms and Applications" by Richard Szeliski
3. "Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow" by Aurélien Géron

**Online Courses:**
1. Stanford CS231n: Convolutional Neural Networks for Visual Recognition
2. Fast.ai Practical Deep Learning for Coders
3. Coursera: Deep Learning Specialization by Andrew Ng

**Websites:**
1. Papers With Code: https://paperswithcode.com/
2. ArXiv: https://arxiv.org/
3. Towards Data Science: https://towardsdatascience.com/

---

## Conclusion

YOLOv3 represents a significant advancement in real-time object detection, balancing speed and accuracy effectively. Its single-stage architecture, multi-scale predictions, and robust feature extraction make it suitable for a wide range of applications.

### Key Takeaways:

1. **Architecture:** Darknet-53 backbone with Feature Pyramid Network
2. **Innovation:** Multi-scale predictions (13×13, 26×26, 52×52)
3. **Training:** Complex loss function optimizing localization, objectness, and classification
4. **Performance:** Real-time speed with competitive accuracy
5. **Practical:** Easy to implement using OpenCV and pretrained weights

### Future Directions:

Since YOLOv3 (2018), the YOLO series has continued evolving:
- YOLOv4 (2020): Further accuracy improvements
- YOLOv5 (2020): PyTorch implementation, easier to use
- YOLOv6, YOLOv7 (2022): Industrial applications
- YOLOv8 (2023): Latest version with state-of-the-art performance

This documentation provides a comprehensive understanding of YOLOv3's inner workings, suitable for academic study and practical implementation.

---

**Document prepared for university project**
**Date:** 2026
**Topic:** YOLOv3 Object Detection - Complete Technical Analysis

---

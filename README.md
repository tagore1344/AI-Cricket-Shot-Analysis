# \# AI-Based Cricket Shot Recognition and Performance Analysis

# 

# End-to-end Deep Learning and Computer Vision application for cricket batting shot recognition (\*\*MobileNetV2 + Stacked GRU\*\*) and biomechanical pose analysis (\*\*MediaPipe Pose\*\*), delivered through a multi-page \*\*Streamlit\*\* dashboard.

# 

# \## Features

# \- \*\*Video Validation \& Upload:\*\* Supports `.mp4`, `.avi`, and `.mov` clips with resolution, FPS, duration, and frame-count checks.

# \- \*\*Cricket Shot Classification:\*\* Uniformly extracts 16 frames (`224x224`), encodes spatial features with pretrained MobileNetV2, and classifies temporal motion with a stacked GRU + Softmax layer.

# \- \*\*Biomechanical Pose Analysis:\*\* Tracks 12 upper- and lower-body landmarks via MediaPipe Pose to compute elbow/knee angles, shoulder/hip tilt, balance offset, smoothness index, and skeleton overlay videos.

# \- \*\*Sports Analytics Dashboard:\*\* Displays session history, shot distributions, and independent test-set evaluation metrics.

# 

# \## Technology Stack

# \- \*\*Deep Learning:\*\* Python 3.11, TensorFlow / Keras, MobileNetV2, GRU

# \- \*\*Computer Vision:\*\* OpenCV, MediaPipe Pose

# \- \*\*ML \& Visualization:\*\* NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, Plotly

# \- \*\*Frontend:\*\* Streamlit

# \- \*\*Dataset:\*\* `rokmr/cricket-shot` (Apache-2.0, 1,740 deduplicated verified clips across 10 classes)

# 

# \## Experimental Results (Independent Leak-Free Test Split)

# | Model Scope | Test Samples | Test Accuracy | Top-2 Accuracy | Macro Precision | Macro F1-Score |

# |---|---:|---:|---:|---:|---:|

# | \*\*5-Class Baseline\*\* | 134 | 94.03% | 98.51% | 94.77% | 94.10% |

# | \*\*10-Class Full Model\*\* | 267 | 80.15% | 89.51% | 81.77% | 80.35% |

# 

# \## How to Run from GitHub (Windows 11)

# 

# \### 1. Clone and Set Up Virtual Environment

# ```powershell

# git clone \[https://github.com/tagore1344/AI-Cricket-Shot-Analysis.git](https://github.com/tagore1344/AI-Cricket-Shot-Analysis.git)

# cd AI-Cricket-Shot-Analysis

# py -3.11 -m venv venv

# .\\venv\\Scripts\\Activate.ps1

# pip install -r requirements.txt


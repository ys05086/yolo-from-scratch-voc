# YOLO V1 from scratch - PASCAL VOC 2012

YOLOv1 implemented from scratch in PyTorch for object detection on PASCAL VOC 2012. 
I wrote all the code.
The network, target encoding, loss function and training loop are done. NMS and mAP evaluation are still in progress.

[한국어 설명](#한국어-설명)

## Used Language / Frameworks / Library
- Python
- PyTorch
- NumPy, OpenCV, tqdm


## Details & Features
### Network
- 24 conv layers and 2 fully connected layers, as in the paper. BatchNorm is added after every conv layer.
- Input 448x448, output 7 x 7 x 30 (2 boxes x 5 values + 20 classes). About 272M parameters.

### Target Encoding
- The image is divided into a 7x7 grid, and the cell that has the center of an object is responsible for it.
- Each cell stores x, y (position inside the cell), w, h (ratio to the image), confidence, and a one-hot class.
- If two objects fall in the same cell, only the first one is used.

### Loss Function
- Coordinate loss (weight 5), confidence loss (weight 0.5 for cells without an object), and class loss.
- As in the paper, the network predicts the square root of w and h.
- The box with the higher IoU is responsible for the object, and that IoU is the target of its confidence.

### Data
- PASCAL VOC 2012. The XML annotations are parsed directly, and images are resized to 448x448.
- 1,400 random images are kept for testing.


## Training
| Setting | Value |
|---|---|
| Optimizer | Adam, weight decay 1e-5 |
| Learning rate | 1e-5, x0.1 at 25k and 40k iterations |
| Mini-batch size | 32 |
| Iterations | 50k |

<!-- TODO: 실제로 쓴 learning rate와 batch size로 맞추기 -->


## How to Run
1. Set `annotation_path` and `image_path` in `main.py`.

   ```
   VOC2012/
     Annotations/
     JPEGImages/
   ```

2. Run it. If the GPU memory is not enough, lower `batch_size`.

   ```bash
   python main.py
   ```


## WIP
- NMS
- mAP evaluation
- Saving checkpoints
- Training results


## References
- J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," CVPR, 2016.


---


# 한국어 설명

YOLO V1 직접 구현 - PASCAL VOC 2012

객체 검출 모델 YOLOv1을 PyTorch로 처음부터 직접 구현함. 
데이터는 PASCAL VOC 2012이고, 코드는 전부 본인이 작성함.
네트워크, 정답 인코딩, 로스 함수, 학습 루프까지 구현했고, NMS와 mAP 평가는 진행중임.


## 사용된 언어 / 프레임워크 / 라이브러리
- Python
- PyTorch
- NumPy, OpenCV, tqdm


## 세부 내용 및 특징
### 네트워크
- 논문과 같이 Conv 24층과 Fully connected 2층으로 구성함. 모든 Conv 뒤에 BatchNorm을 추가함.
- 입력은 448x448, 출력은 7 x 7 x 30 (박스 2개 x 값 5개 + 클래스 20개). 파라미터는 약 2억 7,200만 개임.

### 정답 인코딩
- 이미지를 7x7 격자로 나누고, 물체의 중심이 있는 칸이 그 물체를 담당함.
- 각 칸에 x, y(칸 안의 위치), w, h(이미지 대비 비율), confidence, one-hot 클래스를 저장함.
- 한 칸에 물체가 두 개 이상이면 첫 번째 물체만 사용함.

### 로스 함수
- 좌표 로스(가중치 5), confidence 로스(물체가 없는 칸은 가중치 0.5), 클래스 로스로 구성함.
- 논문과 같이 네트워크가 w, h의 제곱근을 예측함.
- 두 박스 중 IoU가 높은 박스가 물체를 담당하고, 그 IoU가 confidence의 정답이 됨.

### 데이터
- PASCAL VOC 2012의 XML을 직접 읽어서 사용하고, 이미지는 448x448로 조정함.
- 무작위로 고른 1,400장을 테스트용으로 분리함.


## 학습 설정
| 항목 | 값 |
|---|---|
| Optimizer | Adam, weight decay 1e-5 |
| Learning rate | 1e-5, 25k / 40k iteration에서 x0.1 |
| 미니배치 크기 | 32 |
| Iteration | 50k |


## 실행 방법
1. `main.py`에서 `annotation_path`와 `image_path`를 정함.

   ```
   VOC2012/
     Annotations/
     JPEGImages/
   ```

2. 실행함. GPU 메모리가 부족하면 `batch_size`를 줄임.

   ```bash
   python main.py
   ```


## 진행중
- NMS
- mAP 평가
- 체크포인트 저장
- 학습 결과

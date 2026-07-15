# Dataset Folder Structure

This folder contains the food freshness dataset used for training the deep learning models.

## 📁 Structure

```
Dataset/
├── Fresh/
│   ├── FreshApple/
│   ├── FreshBanana/
│   ├── FreshCarrot/
│   ├── FreshCucumber/
│   ├── FreshMango/
│   ├── FreshOrange/
│   ├── FreshPotato/
│   └── FreshTomato/
└── Rotten/
    ├── RottenApple/
    ├── RottenBanana/
    ├── RottenCarrot/
    ├── RottenCucumber/
    ├── RottenMango/
    ├── RottenOrange/
    ├── RottenPotato/
    └── RottenTomato/
```

## 📊 Dataset Information

- **Total Size**: 6.41 GB
- **Total Classes**: 13 food categories
- **Labels**: Fresh / Rotten
- **Image Format**: JPG, JPEG, PNG
- **Image Size**: Resized to 128x128 during preprocessing

## 🔗 Dataset Source

Download the dataset from:
[Food Freshness Dataset on Kaggle](https://www.kaggle.com/datasets/ulnnproject/food-freshness-dataset)

## 📝 Usage

1. Download the dataset from the link above
2. Extract and place images in the appropriate Fresh/Rotten subfolders
3. Run preprocessing: `python preprocess_data.py`
4. Train models: `python train_models.py`

## 🎯 Preprocessing Applied

- Resize to 128x128
- Gaussian blur for noise reduction
- Normalization (0-1 range)
- Data augmentation:
  - Horizontal flipping
  - Rotation (±15°, 180°)
  - Brightness adjustment

## 📈 Training Details

- **Batch Size**: 32
- **Epochs**: 50
- **Train/Val Split**: 80/20
- **Optimizer**: Adam (lr=0.0001)
- **Loss**: Categorical Crossentropy

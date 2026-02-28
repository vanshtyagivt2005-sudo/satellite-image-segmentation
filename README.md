# Satellite Image Segmentation Using Classical Machine Learning

## Project Overview

This project demonstrates that classical Machine Learning techniques can effectively segment satellite imagery into meaningful land-cover classes. By treating every pixel as a data point with spectral features, we apply **PCA** for dimensionality reduction and **K-Means / DBSCAN** for unsupervised clustering — proving a deep mathematical understanding of how computers interpret visual data.

### The Core Concept

To a computer, a satellite image is not a picture — it is a **Multivariate Data Object**.

```
Image Tensor (H × W × C)  →  reshape  →  Feature Matrix (N × C)
   3D Array                                  2D Table
   (512 × 512 × 4)                          (262,144 × 4)
```

Each pixel becomes a row with spectral band values (Red, Green, Blue, NIR) as features.

---

## Techniques Used

| Step | Technique               | Description                                                      |
| ---- | ----------------------- | ---------------------------------------------------------------- |
| 1    | **Data Representation** | Reshape 3D image tensor → 2D feature matrix                      |
| 2    | **Normalization**       | Min-Max Scaling for distance-based algorithms                    |
| 3    | **PCA**                 | Reduce correlated bands → 2 principal components (95%+ variance) |
| 4    | **K-Means Clustering**  | Partition pixels into k land-cover classes                       |
| 5    | **DBSCAN**              | Density-based clustering for anomaly detection                   |
| 6    | **Evaluation**          | Silhouette Score, Calinski-Harabasz, Davies-Bouldin indices      |

---

##  Project Structure

```
satellite-image-segmentation/
├── satellite_segmentation.ipynb   # Main Jupyter Notebook (complete pipeline)
├── README.md                      # Project documentation
└── outputs/                       # Generated segmentation maps (after running)
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- Jupyter Notebook / JupyterLab / VS Code with Jupyter extension

### Installation

```bash
# Clone or navigate to the project directory
cd satellite-image-segmentation

# Install required packages
pip install numpy pandas matplotlib scikit-learn scikit-image

# Optional: For real satellite GeoTIFF data
pip install rasterio earthpy
```

### Running the Notebook

```bash
jupyter notebook satellite_segmentation.ipynb
```

Or open directly in **VS Code** with the Jupyter extension.

---

##  Data

### Supported Data Sources

| Source                  | Format      | Bands        | Description                                                                       |
| ----------------------- | ----------- | ------------ | --------------------------------------------------------------------------------- |
| **Synthetic** (default) | NumPy array | R, G, B, NIR | Auto-generated realistic satellite data                                           |
| **Landsat 8**           | GeoTIFF     | 11 bands     | Free from [USGS EarthExplorer](https://earthexplorer.usgs.gov/)                   |
| **EuroSAT**             | JPEG/PNG    | R, G, B      | Available on [Kaggle](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset) |
| **Sentinel-2**          | GeoTIFF     | 13 bands     | Free from [Copernicus Open Access Hub](https://scihub.copernicus.eu/)             |

The notebook includes a synthetic data generator that creates realistic multispectral satellite images with 4 known land-cover classes, enabling immediate execution without downloading external data.

### Why NIR (Near-Infrared)?

- **Water** absorbs NIR → appears very dark
- **Healthy vegetation** strongly reflects NIR → appears bright
- This spectral difference gives clustering algorithms a massive mathematical advantage

---

##  Mathematical Foundation

### Image as a Multivariate Dataset

```
A(h × w × c)  ──reshape──▶  M(n × c)     where n = h × w

Example:  (512 × 512 × 4)  →  (262144 × 4)
          3D Image Tensor       2D Feature Matrix
```

### PCA — Principal Component Analysis

```
1. Compute covariance matrix:     Σ = (1 / n-1) · Xᵀ · X
2. Eigendecomposition:            Σ · v = λ · v
3. Project onto top-k eigenvectors to reduce dimensionality
```

### K-Means Objective

```
minimize  WCSS = Σ (i=1 to k) Σ (x ∈ Cᵢ) ‖x - μᵢ‖²

Where:  k   = number of clusters
        Cᵢ  = set of points in cluster i
        μᵢ  = centroid of cluster Cᵢ
        ‖·‖² = squared Euclidean distance
```

### Silhouette Score

```
s(i) = [ b(i) - a(i) ] / max( a(i), b(i) )       ∈ [-1, 1]

Where:  a(i) = mean intra-cluster distance (compactness)
        b(i) = mean nearest-cluster distance (separation)
        +1 = perfectly clustered  |  0 = overlapping  |  -1 = misclassified
```

---

##  Results

The pipeline produces:

1. **Segmentation Map** — Color-coded image showing discovered land-cover classes
2. **Spectral Signatures** — Mean reflectance per cluster across all bands
3. **PCA Visualization** — Pixel clusters in reduced 2D principal component space
4. **Evaluation Metrics** — Quantitative proof of clustering quality
5. **Variance Analysis** — Statistical proof that between-cluster variance ≫ within-cluster variance

### Sample Output

```
Cluster 0 → 💧 WATER         (low reflectance, very low NIR)
Cluster 1 → 🌲 DENSE FOREST  (high NIR reflectance)
Cluster 2 → 🏗️ URBAN          (high broadband reflectance)
Cluster 3 → 🏜️ BARE EARTH     (high Red, moderate NIR)
```

---

## 🛠️ Technologies

- **NumPy** — Numerical computing & array operations
- **Pandas** — Data manipulation & statistical analysis
- **Matplotlib** — Visualization & plotting
- **scikit-learn** — PCA, K-Means, DBSCAN, evaluation metrics
- **scikit-image** — Image I/O & processing
- **rasterio** _(optional)_ — GeoTIFF satellite data loading

---

##  Key Takeaways

1. **No labels needed** — The algorithm discovers land-cover classes purely from spectral patterns
2. **Classical ML works** — PCA + K-Means effectively segments satellite imagery without neural networks
3. **NIR is powerful** — The Near-Infrared band provides crucial discrimination between vegetation and water
4. **Math matters** — Understanding tensor reshaping, covariance, and distance metrics is fundamental
5. **Evaluation is possible** — Silhouette scores and variance ratios prove segmentation quality without ground truth

---

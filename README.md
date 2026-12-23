# E-Commerce Delivery Delay Prediction

**Machine Learning Zoomcamp 2026 | Capstone Project 1**

## 1. Problem Description

Late deliveries are a significant operational challenge for e-commerce businesses. They can negatively affect customer satisfaction, operational costs, customer retention, and marketplace reputation.

This project develops a binary classification model that estimates whether an e-commerce order will arrive after its estimated delivery date using information available at the time of purchase.

The prediction service could help marketplace operators identify potentially delayed orders and prioritize proactive interventions.

## 2. Dataset

The project uses the Brazilian E-Commerce Public Dataset by Olist.

Dataset source: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

The original orders dataset contains 99,441 orders. After filtering for delivered orders with valid delivery timestamps, 96,470 orders were retained.

| Target class | Orders | Percentage |
|---|---:|---:|
| On-time delivery | 89,936 | 93.23% |
| Late delivery | 6,534 | 6.77% |
| Total | 96,470 | 100% |

The target variable is `is_late`:

- `0`: Delivered on or before the estimated delivery calendar date.
- `1`: Delivered after the estimated delivery calendar date.

## 3. Exploratory Data Analysis

The exploratory analysis examined:

- Class imbalance.
- Order purchase patterns.
- Estimated delivery duration.
- Geographic distribution of late deliveries.
- Product weight and volume.
- Order price and freight costs.
- Interstate and intrastate deliveries.
- Distance between sellers and customers.
- Changes in delivery performance over time.

Selected findings:

- Interstate orders had a late delivery rate of approximately 8.03%, compared with 4.52% for orders where all sellers were in the customer's state.
- Late orders had a mean estimated geographic shipping distance of approximately 767 km, compared with 588 km for on-time orders.
- Late delivery rates varied substantially across different months.

## 4. Feature Engineering

The final model uses 22 input features, including:

- Purchase day of the week and hour.
- Estimated delivery duration.
- Order value and freight cost.
- Number of items, products and sellers.
- Product weight and volume.
- Product category count.
- Seller and customer state relationships.
- Geographic distance statistics.
- Geographic data coverage.
- Customer state.

Geographic distances were calculated using the Haversine formula and median coordinates associated with ZIP code prefixes.

Features containing information unavailable at prediction time, such as actual delivery timestamps and customer reviews, were excluded to reduce target leakage.

## 5. Model Training and Selection

The following classification algorithms were evaluated:

- Logistic Regression.
- Class-weighted Logistic Regression.
- Decision Tree.
- Random Forest.
- XGBoost.

The project uses chronological training, validation and test splits rather than random splitting to better represent future prediction conditions.

Label availability was also considered when constructing the training and validation datasets.

The selected deployment model is a Random Forest classifier with the following hyperparameters:

| Parameter | Value |
|---|---|
| n_estimators | 100 |
| max_depth | 3 |
| min_samples_leaf | 50 |
| random_state | 42 |

The preprocessing pipeline includes median imputation, numerical feature scaling and categorical one-hot encoding.

The trained pipeline and classification threshold are serialized together in `models/model.bin`.

## 6. Model Evaluation

The final deployment prototype achieved the following validation results:

| Metric | Value |
|---|---:|
| ROC AUC | 0.6941 |
| Average Precision | 0.1808 |
| Precision | 0.2206 |
| Recall | 0.3828 |
| F1 Score | 0.2799 |
| Accuracy | 0.8295 |
| Decision threshold | 0.0709183 |

An earlier Random Forest configuration achieved an independent chronological test ROC AUC of 0.5577 and Average Precision of 0.0433.

This weaker test performance motivated further temporal validation and the removal of purchase month from the deployment model.

The revised model demonstrated improved average ROC AUC across six monthly walk-forward validation folds. However, its performance has not been independently established on a new, untouched test dataset.

## 7. Project Structure

```text
delivery-delay-prediction/
├── data/
├── images/
│   └── aws-environment.png
├── models/
│   └── model.bin
├── notebook.ipynb
├── train.py
├── predict.py
├── test.py
├── Dockerfile
├── pyproject.toml
├── uv.lock
├── .dockerignore
├── .ebignore
├── .gitignore
└── README.md
```

The dataset is excluded from version control and must be downloaded separately.

## 8. Installation and Reproducibility

Requirements:

- Python 3.12
- uv
- Docker (for containerized deployment)

Clone the repository:

```bash
git clone https://github.com/emmanuelnkemka/delivery-delay-prediction.git
cd delivery-delay-prediction
```

Install the project dependencies:

```bash
uv sync --locked
```

Download the Olist dataset from Kaggle and extract the following six files into the `data/` directory:

```text
olist_orders_dataset.csv
olist_customers_dataset.csv
olist_order_items_dataset.csv
olist_products_dataset.csv
olist_sellers_dataset.csv
olist_geolocation_dataset.csv
```

Train the model:

```bash
uv run python train.py
```

The trained model and classification threshold will be saved to:

```text
models/model.bin
```

To explore the analysis notebook:

```bash
uv run jupyter notebook
```

Open `notebook.ipynb`.

## 9. Local Deployment

Start the prediction service using Gunicorn:

```bash
uv run gunicorn --bind 127.0.0.1:9696 --workers 1 predict:app
```

In another terminal, test the health endpoint:

```bash
curl http://localhost:9696/
```

Expected response:

```json
{"status":"healthy"}
```

Test the prediction endpoint:

```bash
uv run python test.py
```

Example prediction response:

```json
{
  "late": true,
  "late_probability": 0.0772559115643042,
  "threshold": 0.07091830505289715
}
```

The `late_probability` represents the model's estimated probability score. It has not been calibrated as a real-world probability.

The binary prediction is determined by comparing the score with the selected classification threshold.

## 10. Docker Deployment

Build the Docker image:

```bash
docker build -t delivery-delay-prediction:v2 .
```

Run the container:

```bash
docker run --rm -it -p 127.0.0.1:9696:9696 delivery-delay-prediction:v2
```

From another terminal:

```bash
uv run python test.py
```

The Dockerized application uses Flask, Gunicorn and the serialized scikit-learn pipeline.

## 11. AWS Cloud Deployment

The application was successfully deployed to AWS Elastic Beanstalk on December 23, 2026 (UTC).

Deployment configuration:

| Component | Configuration |
|---|---|
| Cloud provider | Amazon Web Services |
| Deployment service | Elastic Beanstalk |
| Region | us-east-2 (Ohio) |
| Platform | Docker on Amazon Linux 2023 |
| EC2 instance | t3.small |
| Environment type | Single instance |
| Application server | Gunicorn |
| Reverse proxy | NGINX |
| Application framework | Flask |

### Deployment Architecture

```text
Client
  |
  v
AWS Elastic Beanstalk
  |
  v
EC2 Instance
  |
  v
NGINX
  |
  v
Docker Container
  |
  v
Gunicorn + Flask
  |
  v
Random Forest Prediction Pipeline
```

### Deployment Evidence

![AWS Elastic Beanstalk Environment](images/aws-environment.png)

The AWS environment reported:

```text
Environment: delivery-delay-env
Status: Ready
Health: Green
```

The cloud health endpoint returned:

```text
HTTP/1.1 200 OK
Server: nginx/1.30.8
{"status":"healthy"}
```

The cloud prediction test returned the same model output as the local deployment.

The test script supports alternative deployment endpoints through the `PREDICT_URL` environment variable:

```bash
PREDICT_URL="http://YOUR-ENVIRONMENT-URL/predict" uv run python test.py
```

### Infrastructure Cleanup

The AWS environment was terminated after deployment testing to minimize ongoing infrastructure costs.

The previous public endpoint is therefore no longer available. The application remains reproducible locally using Docker.

## 12. Limitations and Future Improvements

- The dataset is historical and represents a specific Brazilian e-commerce marketplace.
- The target classes are highly imbalanced.
- Delivery delay rates and feature distributions change over time.
- The earlier model demonstrated weak generalization on an independent chronological test set.
- The revised deployment model requires further independent evaluation.
- Geographic distance is an approximation rather than actual road or shipping distance.
- The model is trained on delivered orders and does not predict cancellations or undelivered orders.
- Prediction scores have not been calibrated.
- The deployed API was an educational demonstration without production authentication or HTTPS.

Future improvements could include more recent data, probability calibration, improved temporal validation, input validation and model monitoring.

## 13. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Jupyter Notebook
- Flask
- Gunicorn
- uv
- Docker
- AWS Elastic Beanstalk
- Amazon EC2
- Amazon S3
- Git and GitHub

## Author

**Emmanuel Nkemka**

Machine Learning Zoomcamp 2026

GitHub: https://github.com/emmanuelnkemka
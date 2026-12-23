import pickle
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import precision_recall_curve
# Data loading

df_orders = pd.read_csv('data/olist_orders_dataset.csv')
df_customers = pd.read_csv('data/olist_customers_dataset.csv')
df_items = pd.read_csv('data/olist_order_items_dataset.csv')
df_products = pd.read_csv('data/olist_products_dataset.csv')
df_sellers = pd.read_csv('data/olist_sellers_dataset.csv')
df_geo = pd.read_csv('data/olist_geolocation_dataset.csv')

print('Data loaded successfully')

print('Orders:', df_orders.shape)
print('Customers:', df_customers.shape)
print('Order items:', df_items.shape)
print('Products:', df_products.shape)
print('Sellers:', df_sellers.shape)
print('Geolocation:', df_geo.shape)
# Data preparation

date_columns = [
    'order_purchase_timestamp',
    'order_delivered_customer_date',
    'order_estimated_delivery_date'
]

for col in date_columns:
    df_orders[col] = pd.to_datetime(df_orders[col])

# Keep delivered orders

# Keep delivered orders with valid delivery dates

df = df_orders[
    (df_orders['order_status'] == 'delivered') &
    (df_orders['order_delivered_customer_date'].notna())
].copy()

# Create target variable

df['is_late'] = (
    df['order_delivered_customer_date'].dt.normalize()
    > df['order_estimated_delivery_date'].dt.normalize()
).astype(int)

print('Delivered orders:', len(df))
print(df['is_late'].value_counts())
print('Late delivery rate:', round(df['is_late'].mean(), 4))
print(df[date_columns].isnull().sum())
df['purchase_dayofweek'] = df['order_purchase_timestamp'].dt.dayofweek

df['purchase_hour'] = df['order_purchase_timestamp'].dt.hour

df['estimated_delivery_days'] = (
    df['order_estimated_delivery_date'].dt.normalize()
    - df['order_purchase_timestamp'].dt.normalize()
).dt.days

print(df['estimated_delivery_days'].describe())

# Merge customer data

df = df.merge(
    df_customers,
    on='customer_id',
    how='left',
    validate='many_to_one'
)

print('Orders after customer merge:', len(df))

print(df['customer_state'].isnull().sum())

print(df['order_id'].is_unique)

# Order item aggregation

df_items_agg = df_items.groupby('order_id').agg(
    total_items=('order_item_id', 'count'),
    total_price=('price', 'sum'),
    total_freight=('freight_value', 'sum'),
    unique_products=('product_id', 'nunique'),
    unique_sellers=('seller_id', 'nunique')
).reset_index()

df = df.merge(
    df_items_agg,
    on='order_id',
    how='left',
    validate='one_to_one'
)

print('Aggregated orders:', len(df_items_agg))
print('Orders after item merge:', len(df))

print(df_items_agg.columns.tolist())

print(df[
    [
        'total_items',
        'total_price',
        'total_freight',
        'unique_products',
        'unique_sellers'
    ]
].isnull().sum())

# Product feature engineering

df_products['product_volume_cm3'] = (
    df_products['product_length_cm']
    * df_products['product_width_cm']
    * df_products['product_height_cm']
)

df_items_products = df_items.merge(
    df_products,
    on='product_id',
    how='left',
    validate='many_to_one'
)

print('Items after product merge:', len(df_items_products))

df_products_agg = df_items_products.groupby('order_id').agg(
    total_weight_g=('product_weight_g', lambda x: x.sum(min_count=len(x))),
    max_weight_g=('product_weight_g', 'max'),
    total_volume_cm3=('product_volume_cm3', lambda x: x.sum(min_count=len(x))),
    max_volume_cm3=('product_volume_cm3', 'max'),
    unique_categories=('product_category_name', 'nunique')
).reset_index()

df = df.merge(
    df_products_agg,
    on='order_id',
    how='left',
    validate='one_to_one'
)

print('Orders after product merge:', len(df))

print(df[
    [
        'total_weight_g',
        'max_weight_g',
        'total_volume_cm3',
        'max_volume_cm3',
        'unique_categories'
    ]
].isnull().sum())

# Seller feature engineering

df_items_sellers = df_items.merge(
    df_sellers,
    on='seller_id',
    how='left',
    validate='many_to_one'
)
df_items_sellers = df_items_sellers.merge(
    df[
        [
            'order_id',
            'customer_state',
            'customer_zip_code_prefix'
        ]
    ],
    on='order_id',
    how='inner',
    validate='many_to_one'
)

print('Delivered order items:', len(df_items_sellers))

df_items_sellers['same_state'] = (
    df_items_sellers['seller_state']
    == df_items_sellers['customer_state']
).astype(int)

print(df_items_sellers['same_state'].value_counts())

df_sellers_agg = df_items_sellers.groupby('order_id').agg(
    all_same_state=('same_state', 'min'),
    any_same_state=('same_state', 'max'),
    same_state_ratio=('same_state', 'mean'),
    unique_seller_states=('seller_state', 'nunique')
).reset_index()

df = df.merge(
    df_sellers_agg,
    on='order_id',
    how='left',
    validate='one_to_one'
)

print('Orders after seller merge:', len(df))

print(df[
    [
        'all_same_state',
        'any_same_state',
        'same_state_ratio',
        'unique_seller_states'
    ]
].isnull().sum())

# Geolocation feature engineering

df_geo_clean = df_geo[
    df_geo['geolocation_lat'].between(-34, 6)
    & df_geo['geolocation_lng'].between(-74, -28)
].copy()

print('Removed coordinates:', len(df_geo) - len(df_geo_clean))

df_geo_agg = df_geo_clean.groupby(
    'geolocation_zip_code_prefix'
).agg(
    latitude=('geolocation_lat', 'median'),
    longitude=('geolocation_lng', 'median')
).reset_index()

df_items_sellers = df_items_sellers.merge(
    df_geo_agg.rename(columns={
        'geolocation_zip_code_prefix': 'seller_zip_code_prefix',
        'latitude': 'seller_lat',
        'longitude': 'seller_lng'
    }),
    on='seller_zip_code_prefix',
    how='left',
    validate='many_to_one'
)

df_items_sellers = df_items_sellers.merge(
    df_geo_agg.rename(columns={
        'geolocation_zip_code_prefix': 'customer_zip_code_prefix',
        'latitude': 'customer_lat',
        'longitude': 'customer_lng'
    }),
    on='customer_zip_code_prefix',
    how='left',
    validate='many_to_one'
)

def haversine(lat1, lon1, lat2, lon2):
    R = 6371

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2)**2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2)**2
    )

    a = np.clip(a, 0, 1)

    return 2 * R * np.arcsin(np.sqrt(a))

df_items_sellers['distance_km'] = haversine(
    df_items_sellers['seller_lat'],
    df_items_sellers['seller_lng'],
    df_items_sellers['customer_lat'],
    df_items_sellers['customer_lng']
)

print(df_items_sellers['distance_km'].describe())
print('Missing distances:', df_items_sellers['distance_km'].isnull().sum())

df_distance_agg = df_items_sellers.groupby('order_id').agg(
    mean_distance_km=('distance_km', 'mean'),
    max_distance_km=('distance_km', 'max'),
    min_distance_km=('distance_km', 'min'),
    distance_coverage=('distance_km', lambda x: x.notna().mean())
).reset_index()

df = df.merge(
    df_distance_agg,
    on='order_id',
    how='left',
    validate='one_to_one'
)

print('Orders after distance merge:', len(df))

print(df[
    [
        'mean_distance_km',
        'max_distance_km',
        'min_distance_km',
        'distance_coverage'
    ]
].isnull().sum())

# Feature selection

numerical = [
    'purchase_dayofweek',
    'purchase_hour',
    'estimated_delivery_days',
    'total_items',
    'total_price',
    'total_freight',
    'unique_products',
    'unique_sellers',
    'total_weight_g',
    'max_weight_g',
    'total_volume_cm3',
    'max_volume_cm3',
    'unique_categories',
    'all_same_state',
    'any_same_state',
    'same_state_ratio',
    'unique_seller_states',
    'mean_distance_km',
    'max_distance_km',
    'min_distance_km',
    'distance_coverage'
]

categorical = [
    'customer_state'
]

features = numerical + categorical

print('Numerical features:', len(numerical))
print('Categorical features:', len(categorical))
print('Total features:', len(features))

# Label availability

delivery_deadline = (
    df['order_estimated_delivery_date'].dt.normalize()
    + pd.Timedelta(days=1)
)

df['label_available_at'] = (
    df['order_delivered_customer_date'].where(
        df['is_late'] == 0,
        delivery_deadline
    )
)
# Modeling dataset

df_model = df[
    ['order_purchase_timestamp', 'label_available_at']
    + features
    + ['is_late']
].copy()

df_model = df_model.sort_values(
    'order_purchase_timestamp'
).reset_index(drop=True)

print('Modeling dataset:', df_model.shape)
print('Earliest order:', df_model['order_purchase_timestamp'].min())
print('Latest order:', df_model['order_purchase_timestamp'].max())

# Chronological data splitting

train_cutoff = pd.Timestamp('2018-03-03 10:08:51')
val_cutoff = pd.Timestamp('2018-05-26 18:18:03')

df_train = df_model[
    df_model['order_purchase_timestamp'] < train_cutoff
].copy()

df_val = df_model[
    (df_model['order_purchase_timestamp'] >= train_cutoff)
    & (df_model['order_purchase_timestamp'] < val_cutoff)
].copy()

df_test = df_model[
    df_model['order_purchase_timestamp'] >= val_cutoff
].copy()

print('Training orders:', len(df_train))
print('Validation orders:', len(df_val))
print('Test orders:', len(df_test))

# Chronological data splitting

train_cutoff = pd.Timestamp('2018-03-03 10:08:51')
val_cutoff = pd.Timestamp('2018-05-26 18:18:03')

df_train = df_model[
    df_model['order_purchase_timestamp'] < train_cutoff
].copy()

df_val = df_model[
    (df_model['order_purchase_timestamp'] >= train_cutoff)
    & (df_model['order_purchase_timestamp'] < val_cutoff)
].copy()

df_test = df_model[
    df_model['order_purchase_timestamp'] >= val_cutoff
].copy()

print('Training orders:', len(df_train))
print('Validation orders:', len(df_val))
print('Test orders:', len(df_test))

# Filter available labels

df_train_ready = df_train[
    df_train['label_available_at'] < train_cutoff
].copy()

df_val_ready = df_val[
    df_val['label_available_at'] < val_cutoff
].copy()

print('Eligible training orders:', len(df_train_ready))
print('Eligible validation orders:', len(df_val_ready))

print('Training late rate:', round(df_train_ready['is_late'].mean(), 4))
print('Validation late rate:', round(df_val_ready['is_late'].mean(), 4))

# Prepare training and validation datasets

X_train = df_train_ready[features].copy()
y_train = df_train_ready['is_late'].values

X_val = df_val_ready[features].copy()
y_val = df_val_ready['is_late'].values

print('X_train:', X_train.shape)
print('y_train:', y_train.shape)

print('X_val:', X_val.shape)
print('y_val:', y_val.shape)

# Preprocessing pipeline

numerical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_pipeline = Pipeline([
    ('encoder', OneHotEncoder(
        handle_unknown='ignore',
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ('numerical', numerical_pipeline, numerical),
    ('categorical', categorical_pipeline, categorical)
])

# Model training

model = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        min_samples_leaf=50,
        random_state=42,
        n_jobs=2
    ))
])

print('Training random forest model...')

model.fit(X_train, y_train)

print('Model training completed')

# Model validation

y_pred = model.predict_proba(X_val)[:, 1]

auc = roc_auc_score(y_val, y_pred)
ap = average_precision_score(y_val, y_pred)

print('Validation ROC-AUC:', round(auc, 4))
print('Validation Average Precision:', round(ap, 4))

# Classification threshold selection

precision, recall, thresholds = precision_recall_curve(
    y_val, y_pred
)

f1 = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_idx = np.argmax(f1)

threshold = thresholds[best_idx]

print('Optimal threshold:', threshold)
print('Precision:', round(precision[best_idx], 4))
print('Recall:', round(recall[best_idx], 4))
print('F1-score:', round(f1[best_idx], 4))

# Save model

output_file = 'models/model.bin'

with open(output_file, 'wb') as f_out:
    pickle.dump((model, threshold), f_out)

print(f'Model saved to {output_file}')
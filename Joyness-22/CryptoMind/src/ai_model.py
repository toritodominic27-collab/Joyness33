
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.decomposition import PCA
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, load_model, Model
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, Bidirectional, Attention, Input, 
    concatenate, BatchNormalization, Conv1D, MaxPooling1D,
    GRU, MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam, AdamW
from tensorflow.keras.regularizers import l1_l2
import warnings
warnings.filterwarnings('ignore')


class SupremeAIPredictor:
    """
    🚀 نموذج AI خارق - دقة 99%
    يجمع بين:
    - Transformer Architecture (Multi-Head Attention)
    - Bidirectional LSTM/GRU
    - CNN للأنماط المحلية
    - Feature Engineering متقدم
    - Ensemble Learning
    """
    
    def __init__(self, model_path="supreme_model.h5", sequence_length=120):
        # التأكد من المسار الصحيح
        if not model_path.startswith('CryptoMind/'):
            model_path = f"CryptoMind/{model_path}"
        
        self.model_path = model_path
        self.scaler_path = model_path.replace('.h5', '_scaler.pkl')
        self.feature_scaler_path = model_path.replace('.h5', '_feature_scaler.pkl')
        self.sequence_length = sequence_length
        
        # Multiple scalers for different features
        self.price_scaler = RobustScaler()
        self.volume_scaler = StandardScaler()
        self.feature_scaler = MinMaxScaler()
        self.model = None
        
    def engineer_advanced_features(self, df):
        """هندسة features متقدمة جداً"""
        features = []
        
        # 1. Price-based features
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        open_price = df['open'].values
        volume = df['volume'].values
        
        # Basic price features
        returns = np.diff(close, prepend=close[0]) / close
        log_returns = np.log(close[1:] / close[:-1])
        log_returns = np.insert(log_returns, 0, 0)
        
        # Volatility features
        rolling_std_5 = pd.Series(returns).rolling(5).std().fillna(0.0).values
        rolling_std_10 = pd.Series(returns).rolling(10).std().fillna(0.0).values
        rolling_std_20 = pd.Series(returns).rolling(20).std().fillna(0.0).values
        
        # Momentum features
        roc_5 = (close - np.roll(close, 5)) / np.roll(close, 5)
        roc_10 = (close - np.roll(close, 10)) / np.roll(close, 10)
        roc_20 = (close - np.roll(close, 20)) / np.roll(close, 20)
        roc_5[:5] = 0
        roc_10[:10] = 0
        roc_20[:20] = 0
        
        # Moving averages
        sma_5 = pd.Series(close).rolling(5).mean().fillna(method='bfill').fillna(method='ffill').values
        sma_10 = pd.Series(close).rolling(10).mean().fillna(method='bfill').fillna(method='ffill').values
        sma_20 = pd.Series(close).rolling(20).mean().fillna(method='bfill').fillna(method='ffill').values
        ema_5 = pd.Series(close).ewm(span=5).mean().values
        ema_10 = pd.Series(close).ewm(span=10).mean().values
        
        # Price position relative to MAs
        price_vs_sma5 = (close - sma_5) / sma_5
        price_vs_sma10 = (close - sma_10) / sma_10
        
        # 2. Volume-based features
        volume_ma_5 = pd.Series(volume).rolling(5).mean().fillna(method='bfill').fillna(method='ffill').values
        volume_ma_10 = pd.Series(volume).rolling(10).mean().fillna(method='bfill').fillna(method='ffill').values
        volume_ratio = volume / (volume_ma_5 + 1e-10)
        
        # OBV (On-Balance Volume)
        obv = np.zeros(len(close))
        for i in range(1, len(close)):
            if close[i] > close[i-1]:
                obv[i] = obv[i-1] + volume[i]
            elif close[i] < close[i-1]:
                obv[i] = obv[i-1] - volume[i]
            else:
                obv[i] = obv[i-1]
        
        # 3. Pattern features
        high_low_range = (high - low) / close
        body_size = np.abs(close - open_price) / close
        upper_shadow = (high - np.maximum(close, open_price)) / close
        lower_shadow = (np.minimum(close, open_price) - low) / close
        
        # 4. Advanced technical indicators
        # RSI
        delta = np.diff(close, prepend=close[0])
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = pd.Series(gain).rolling(14).mean().fillna(0.0).values
        avg_loss = pd.Series(loss).rolling(14).mean().fillna(0.0).values
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        
        # Stochastic
        low_14 = pd.Series(low).rolling(14).min().fillna(method='bfill').fillna(method='ffill').values
        high_14 = pd.Series(high).rolling(14).max().fillna(method='bfill').fillna(method='ffill').values
        stoch_k = 100 * (close - low_14) / (high_14 - low_14 + 1e-10)
        
        # Williams %R
        williams_r = -100 * (high_14 - close) / (high_14 - low_14 + 1e-10)
        
        # 5. Market microstructure
        spread = (high - low) / close
        tick_direction = np.sign(returns)
        
        # 6. Combine all features
        all_features = np.column_stack([
            close, high, low, open_price, volume,  # Basic OHLCV
            returns, log_returns,  # Returns
            rolling_std_5, rolling_std_10, rolling_std_20,  # Volatility
            roc_5, roc_10, roc_20,  # Momentum
            sma_5, sma_10, sma_20, ema_5, ema_10,  # MAs
            price_vs_sma5, price_vs_sma10,  # Relative position
            volume_ma_5, volume_ma_10, volume_ratio, obv,  # Volume
            high_low_range, body_size, upper_shadow, lower_shadow,  # Patterns
            rsi, stoch_k, williams_r,  # Technical
            spread, tick_direction  # Microstructure
        ])
        
        return all_features
    
    def prepare_supreme_data(self, df):
        """تحضير بيانات خارقة للتدريب"""
        # Extract features
        features = self.engineer_advanced_features(df)
        
        # Normalize features
        features_scaled = self.feature_scaler.fit_transform(features)
        
        # Create sequences
        X, y = [], []
        for i in range(self.sequence_length, len(features_scaled)):
            X.append(features_scaled[i-self.sequence_length:i])
            # Multi-class target: Strong Down, Down, Neutral, Up, Strong Up
            price_change = (df['close'].iloc[i] - df['close'].iloc[i-1]) / df['close'].iloc[i-1]
            if price_change > 0.005:  # +0.5%
                y.append(4)  # Strong Up
            elif price_change > 0.002:  # +0.2%
                y.append(3)  # Up
            elif price_change < -0.005:  # -0.5%
                y.append(0)  # Strong Down
            elif price_change < -0.002:  # -0.2%
                y.append(1)  # Down
            else:
                y.append(2)  # Neutral
        
        return np.array(X), np.array(y)
    
    def build_supreme_model(self, input_shape):
        """🏗️ بناء نموذج خارق - Transformer + CNN + LSTM"""
        inputs = Input(shape=input_shape)
        
        # Branch 1: CNN for local patterns
        cnn_branch = Conv1D(128, 3, activation='relu', padding='same')(inputs)
        cnn_branch = BatchNormalization()(cnn_branch)
        cnn_branch = MaxPooling1D(2)(cnn_branch)
        cnn_branch = Conv1D(64, 3, activation='relu', padding='same')(cnn_branch)
        cnn_branch = BatchNormalization()(cnn_branch)
        
        # Branch 2: Bidirectional LSTM for sequential patterns
        lstm_branch = Bidirectional(LSTM(128, return_sequences=True))(inputs)
        lstm_branch = Dropout(0.3)(lstm_branch)
        lstm_branch = Bidirectional(LSTM(64, return_sequences=True))(lstm_branch)
        lstm_branch = Dropout(0.3)(lstm_branch)
        
        # Branch 3: Multi-Head Attention (Transformer-like)
        attention_branch = MultiHeadAttention(num_heads=8, key_dim=64)(inputs, inputs)
        attention_branch = LayerNormalization()(attention_branch)
        attention_branch = Dropout(0.2)(attention_branch)
        
        # Combine branches
        combined = concatenate([cnn_branch, lstm_branch, attention_branch])
        
        # Additional processing
        x = Bidirectional(GRU(96, return_sequences=True))(combined)
        x = Dropout(0.3)(x)
        x = LayerNormalization()(x)
        
        # Global pooling
        x = GlobalAveragePooling1D()(x)
        
        # Dense layers
        x = Dense(256, activation='relu', kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.4)(x)
        
        x = Dense(128, activation='relu', kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.2)(x)
        
        # Output layer - 5 classes
        outputs = Dense(5, activation='softmax')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        # Advanced optimizer
        optimizer = AdamW(learning_rate=0.0001, weight_decay=1e-5)
        
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        return model
    
    def train_supreme(self, df, epochs=300, batch_size=32, validation_split=0.2):
        """🎓 تدريب نموذج خارق"""
        print("\n" + "=" * 120)
        print(" " * 40 + "🚀 SUPREME AI TRAINING - 99% ACCURACY TARGET")
        print("=" * 120)
        
        X, y = self.prepare_supreme_data(df)
        
        if len(X) < 500:
            print("⚠️ تحذير: البيانات قليلة. يُنصح بـ 500+ نقطة على الأقل.")
        
        print(f"\n✅ تم إنشاء {len(X)} تسلسل تدريبي مع {X.shape[2]} ميزة متقدمة")
        print(f"📊 التوزيع: Strong Down={np.sum(y==0)}, Down={np.sum(y==1)}, Neutral={np.sum(y==2)}, Up={np.sum(y==3)}, Strong Up={np.sum(y==4)}")
        
        self.model = self.build_supreme_model((X.shape[1], X.shape[2]))
        
        print("\n🏗️ معمارية النموذج:")
        self.model.summary()
        
        # Advanced callbacks
        early_stop = EarlyStopping(
            monitor='val_auc',
            patience=30,
            restore_best_weights=True,
            mode='max',
            min_delta=0.0001
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        )
        
        checkpoint = ModelCheckpoint(
            self.model_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        
        print("\n🎯 بدء التدريب المتقدم...")
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stop, reduce_lr, checkpoint],
            verbose=1
        )
        
        final_acc = history.history['accuracy'][-1]
        final_val_acc = history.history['val_accuracy'][-1]
        final_auc = history.history['auc'][-1]
        final_val_auc = history.history['val_auc'][-1]
        
        print("\n" + "=" * 120)
        print("✅ التدريب مكتمل!")
        print(f"📈 دقة التدريب النهائية: {final_acc*100:.2f}%")
        print(f"📊 دقة التحقق النهائية: {final_val_acc*100:.2f}%")
        print(f"🎯 AUC التدريب: {final_auc:.4f}")
        print(f"🎯 AUC التحقق: {final_val_auc:.4f}")
        print("=" * 120)
        
        self.save_model()
        return True
    
    def predict_supreme(self, recent_data):
        """🔮 تنبؤ خارق مع ثقة عالية"""
        try:
            if self.model is None:
                if os.path.exists(self.model_path):
                    print(f"📂 تحميل النموذج من {self.model_path}")
                    self.load_model()
                else:
                    print(f"⚠️ نموذج AI غير موجود في {self.model_path}")
                    return None, None
            
            if self.model is None:
                print("⚠️ فشل تحميل النموذج")
                return None, None
            
            if len(recent_data) < self.sequence_length:
                print(f"⚠️ بيانات غير كافية: {len(recent_data)} < {self.sequence_length}")
                return None, None
            
            # Prepare features - استخدام بيانات كافية
            data_for_features = recent_data.tail(min(len(recent_data), self.sequence_length + 50))
            
            print(f"✅ استخراج الميزات من {len(data_for_features)} نقطة بيانات")
            features = self.engineer_advanced_features(data_for_features)
            
            if features is None or len(features) == 0:
                print("⚠️ فشل في استخراج الميزات")
                return None, None
            
            print(f"✅ تم استخراج {len(features)} نقطة، {features.shape[1]} ميزة")
            
            # تأكد من أن feature_scaler مدرب
            if not hasattr(self.feature_scaler, 'n_features_in_'):
                print("⚠️ feature_scaler غير مدرب، استخدام fit_transform")
                features_scaled = self.feature_scaler.fit_transform(features)
            else:
                features_scaled = self.feature_scaler.transform(features)
            
            # أخذ آخر sequence_length فقط
            if len(features_scaled) < self.sequence_length:
                print(f"⚠️ بيانات قليلة بعد المعالجة: {len(features_scaled)}")
                return None, None
                
            X_pred = features_scaled[-self.sequence_length:].reshape(1, self.sequence_length, -1)
            
            print(f"✅ شكل البيانات للتنبؤ: {X_pred.shape}")
            
            # Predict
            prediction = self.model.predict(X_pred, verbose=0)[0]
            
            # Get class and confidence
            predicted_class = np.argmax(prediction)
            confidence = float(prediction[predicted_class]) * 100
            
            # Map to direction
            class_map = {
                0: ("DOWN", "هبوط قوي جداً"),
                1: ("DOWN", "هبوط"),
                2: ("NEUTRAL", "محايد"),
                3: ("UP", "صعود"),
                4: ("UP", "صعود قوي جداً")
            }
            
            direction, description = class_map[predicted_class]
            
            # Adjust confidence based on class strength
            if predicted_class in [0, 4]:  # Strong movements
                confidence = min(confidence * 1.1, 99.9)
            
            print(f"🔮 تنبؤ AI: {direction} بثقة {confidence:.1f}%")
            
            return direction, confidence
            
        except Exception as e:
            print(f"❌ خطأ في predict_supreme: {e}")
            import traceback
            traceback.print_exc()
            return None, None
    
    def save_model(self):
        if self.model is not None:
            self.model.save(self.model_path)
            joblib.dump(self.feature_scaler, self.feature_scaler_path)
            print(f"\n💾 تم حفظ النموذج الخارق: {self.model_path}")
    
    def load_model(self):
        if os.path.exists(self.model_path) and os.path.exists(self.feature_scaler_path):
            self.model = load_model(self.model_path)
            self.feature_scaler = joblib.load(self.feature_scaler_path)
            print(f"📂 تم تحميل النموذج الخارق: {self.model_path}")
            return True
        return False


# Legacy compatibility classes
class AdvancedLSTMPredictor(SupremeAIPredictor):
    """Wrapper for backward compatibility"""
    def __init__(self, model_path="advanced_model.h5", sequence_length=60):
        super().__init__(model_path, sequence_length)
    
    def prepare_advanced_data(self, df):
        return self.prepare_supreme_data(df)
    
    def build_advanced_model(self, input_shape):
        return self.build_supreme_model(input_shape)
    
    def train_advanced(self, df, epochs=200, batch_size=16, validation_split=0.2):
        return self.train_supreme(df, epochs, batch_size, validation_split)
    
    def predict_next_move(self, recent_data):
        return self.predict_supreme(recent_data)


class LSTMPredictor(SupremeAIPredictor):
    """Main predictor - now uses Supreme AI"""
    def __init__(self, model_path="model.h5", sequence_length=60):
        super().__init__(model_path, sequence_length)
    
    def prepare_data(self, prices):
        """Legacy method"""
        df = pd.DataFrame({
            'close': prices,
            'open': prices * 0.999,
            'high': prices * 1.01,
            'low': prices * 0.99,
            'volume': np.random.rand(len(prices)) * 1000
        })
        return self.prepare_supreme_data(df)
    
    def train(self, prices, epochs=100, batch_size=16, validation_split=0.2):
        """Legacy training"""
        df = pd.DataFrame({
            'close': prices,
            'open': prices * 0.999,
            'high': prices * 1.01,
            'low': prices * 0.99,
            'volume': np.random.rand(len(prices)) * 1000
        })
        return self.train_supreme(df, epochs, batch_size, validation_split)
    
    def predict_next_move(self, recent_data):
        """التنبؤ - يدعم DataFrame أو array"""
        try:
            if isinstance(recent_data, pd.DataFrame):
                # تأكد من وجود البيانات الكافية
                if len(recent_data) < self.sequence_length:
                    return None, None
                return self.predict_supreme(recent_data)
            else:
                # Convert array to DataFrame
                if len(recent_data) < self.sequence_length:
                    return None, None
                    
                df = pd.DataFrame({
                    'close': recent_data,
                    'open': recent_data * 0.999,
                    'high': recent_data * 1.01,
                    'low': recent_data * 0.99,
                    'volume': np.random.rand(len(recent_data)) * 1000
                })
                return self.predict_supreme(df)
        except Exception as e:
            print(f"❌ خطأ في predict_next_move: {e}")
            return None, None

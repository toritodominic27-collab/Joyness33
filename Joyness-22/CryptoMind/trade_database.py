"""
Trade Database - قاعدة بيانات الصفقات
تخزين ومتابعة الصفقات المفتوحة والمغلقة
"""

import sqlite3
import json
from datetime import datetime
from typing import Dict, List, Optional


class TradeDatabase:
    def __init__(self, db_path="trades.db"):
        self.db_path = db_path
        self._create_tables()
    
    def _create_tables(self):
        """إنشاء جداول قاعدة البيانات"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # جدول الصفقات المفتوحة
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS open_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                asset TEXT NOT NULL,
                entry_price REAL NOT NULL,
                current_price REAL,
                signal TEXT NOT NULL,
                target_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                confidence REAL NOT NULL,
                reasoning TEXT,
                entry_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT
            )
        ''')
        
        # جدول الصفقات المغلقة
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS closed_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                asset TEXT NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                signal TEXT NOT NULL,
                profit_loss REAL NOT NULL,
                profit_percent REAL NOT NULL,
                entry_time TIMESTAMP NOT NULL,
                exit_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                success BOOLEAN NOT NULL,
                reasoning TEXT,
                metadata TEXT
            )
        ''')
        
        # جدول التنبيهات
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS trade_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_id INTEGER NOT NULL,
                alert_type TEXT NOT NULL,
                message TEXT NOT NULL,
                price REAL NOT NULL,
                triggered_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (trade_id) REFERENCES open_trades(id)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def add_trade(self, asset: str, entry_price: float, signal: str, 
                  target: float, stop_loss: float, confidence: float, 
                  reasoning: str = "", metadata: dict = None) -> int:
        """إضافة صفقة جديدة"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        metadata_json = json.dumps(metadata) if metadata else "{}"
        
        cursor.execute('''
            INSERT INTO open_trades 
            (asset, entry_price, current_price, signal, target_price, stop_loss, confidence, reasoning, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (asset, entry_price, entry_price, signal, target, stop_loss, confidence, reasoning, metadata_json))
        
        trade_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return trade_id
    
    def update_trade_price(self, trade_id: int, current_price: float):
        """تحديث السعر الحالي للصفقة"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE open_trades 
            SET current_price = ?, last_updated = CURRENT_TIMESTAMP
            WHERE id = ?
        ''', (current_price, trade_id))
        
        conn.commit()
        conn.close()
    
    def close_trade(self, trade_id: int, exit_price: float, reasoning: str = ""):
        """إغلاق صفقة ونقلها للسجل"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # جلب بيانات الصفقة
        cursor.execute('SELECT * FROM open_trades WHERE id = ?', (trade_id,))
        trade = cursor.fetchone()
        
        if not trade:
            conn.close()
            return None
        
        # حساب الربح/الخسارة
        entry_price = trade[2]
        signal = trade[4]
        
        if signal == 'BUY':
            profit_loss = exit_price - entry_price
        else:  # SELL
            profit_loss = entry_price - exit_price
        
        profit_percent = (profit_loss / entry_price) * 100
        success = profit_loss > 0
        
        # نقل للسجل
        cursor.execute('''
            INSERT INTO closed_trades 
            (asset, entry_price, exit_price, signal, profit_loss, profit_percent, 
             entry_time, success, reasoning, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (trade[1], entry_price, exit_price, signal, profit_loss, profit_percent,
              trade[9], success, reasoning, trade[11]))
        
        # حذف من الصفقات المفتوحة
        cursor.execute('DELETE FROM open_trades WHERE id = ?', (trade_id,))
        
        conn.commit()
        conn.close()
        
        return {
            'profit_loss': profit_loss,
            'profit_percent': profit_percent,
            'success': success
        }
    
    def get_open_trades(self) -> List[Dict]:
        """الحصول على جميع الصفقات المفتوحة"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM open_trades')
        rows = cursor.fetchall()
        conn.close()
        
        trades = []
        for row in rows:
            trades.append({
                'id': row[0],
                'asset': row[1],
                'entry_price': row[2],
                'current_price': row[3],
                'signal': row[4],
                'target_price': row[5],
                'stop_loss': row[6],
                'confidence': row[7],
                'reasoning': row[8],
                'entry_time': row[9],
                'last_updated': row[10]
            })
        
        return trades
    
    def get_trade_by_id(self, trade_id: int) -> Optional[Dict]:
        """الحصول على صفقة محددة"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM open_trades WHERE id = ?', (trade_id,))
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            return None
        
        return {
            'id': row[0],
            'asset': row[1],
            'entry_price': row[2],
            'current_price': row[3],
            'signal': row[4],
            'target_price': row[5],
            'stop_loss': row[6],
            'confidence': row[7],
            'reasoning': row[8],
            'entry_time': row[9],
            'last_updated': row[10]
        }
    
    def add_alert(self, trade_id: int, alert_type: str, message: str, price: float):
        """إضافة تنبيه لصفقة"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO trade_alerts (trade_id, alert_type, message, price)
            VALUES (?, ?, ?, ?)
        ''', (trade_id, alert_type, message, price))
        
        conn.commit()
        conn.close()
    
    def get_trade_statistics(self) -> Dict:
        """احصائيات الصفقات"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # عدد الصفقات الناجحة والخاسرة
        cursor.execute('SELECT COUNT(*) FROM closed_trades WHERE success = 1')
        successful_trades = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM closed_trades WHERE success = 0')
        failed_trades = cursor.fetchone()[0]
        
        # متوسط الربح
        cursor.execute('SELECT AVG(profit_percent) FROM closed_trades WHERE success = 1')
        avg_profit = cursor.fetchone()[0] or 0
        
        # متوسط الخسارة
        cursor.execute('SELECT AVG(profit_percent) FROM closed_trades WHERE success = 0')
        avg_loss = cursor.fetchone()[0] or 0
        
        # إجمالي الربح/الخسارة
        cursor.execute('SELECT SUM(profit_loss) FROM closed_trades')
        total_profit_loss = cursor.fetchone()[0] or 0
        
        conn.close()
        
        total_trades = successful_trades + failed_trades
        win_rate = (successful_trades / total_trades * 100) if total_trades > 0 else 0
        
        return {
            'total_trades': total_trades,
            'successful_trades': successful_trades,
            'failed_trades': failed_trades,
            'win_rate': win_rate,
            'avg_profit': avg_profit,
            'avg_loss': avg_loss,
            'total_profit_loss': total_profit_loss
        }


# إنشاء نسخة عامة
trade_db = TradeDatabase()


"""
🧪 محرك Backtesting المتقدم - اختبار دقة التوصيات
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.data_fetcher import BinanceDataFetcher
from scalping_analyzer import ScalpingAnalyzer
import json


class AdvancedBacktestEngine:
    """محرك اختبار متقدم لقياس دقة التوصيات"""
    
    def __init__(self):
        self.fetcher = BinanceDataFetcher()
        self.analyzer = ScalpingAnalyzer()
        
    def run_backtest(self, days=7, initial_capital=100, trade_type="LONG"):
        """
        تشغيل backtesting على بيانات تاريخية
        
        Args:
            days: عدد الأيام للاختبار
            initial_capital: رأس المال الأولي
            trade_type: نوع الصفقات (LONG/SHORT)
        
        Returns:
            dict: نتائج الاختبار الشاملة
        """
        print(f"\n{'='*80}")
        print(f"🧪 بدء Backtesting - {days} أيام | رأس المال: ${initial_capital} | النوع: {trade_type}")
        print(f"{'='*80}\n")
        
        # جلب بيانات تاريخية
        total_minutes = days * 24 * 60
        df = self.fetcher.get_historical_klines_for_ai(interval="1m", limit=min(total_minutes, 1000))
        
        if df is None or df.empty:
            return {"error": "فشل في جلب البيانات التاريخية"}
        
        # نتائج التداول
        trades = []
        capital = initial_capital
        wins = 0
        losses = 0
        total_profit = 0
        
        # محاكاة التداول كل 5 دقائق
        for i in range(100, len(df), 5):
            historical_data = df.iloc[:i]
            current_price = df.iloc[i]['close']
            
            # تحليل الفرصة
            analysis = self._simulate_analysis(historical_data, 10, trade_type)
            
            if analysis['recommendation'] in ['STRONG_BUY', 'BUY', 'STRONG_SELL', 'SELL']:
                # تنفيذ صفقة افتراضية
                entry_price = current_price
                
                # محاكاة النتيجة بعد 10-20 دقيقة
                exit_idx = min(i + np.random.randint(10, 21), len(df) - 1)
                exit_price = df.iloc[exit_idx]['close']
                
                # حساب الربح/الخسارة
                if trade_type == "LONG":
                    profit_loss = ((exit_price - entry_price) / entry_price) * 10
                else:  # SHORT
                    profit_loss = ((entry_price - exit_price) / entry_price) * 10
                
                # تطبيق الرسوم (0.1%)
                profit_loss -= 0.02  # 0.1% entry + 0.1% exit
                
                capital += profit_loss
                total_profit += profit_loss
                
                if profit_loss > 0:
                    wins += 1
                else:
                    losses += 1
                
                trades.append({
                    'timestamp': df.iloc[i]['timestamp'].strftime('%Y-%m-%d %H:%M'),
                    'entry_price': round(entry_price, 2),
                    'exit_price': round(exit_price, 2),
                    'profit_loss': round(profit_loss, 3),
                    'recommendation': analysis['recommendation'],
                    'success_rate': analysis['success_rate']
                })
        
        # حساب الإحصائيات
        total_trades = wins + losses
        win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
        avg_profit = total_profit / total_trades if total_trades > 0 else 0
        roi = ((capital - initial_capital) / initial_capital) * 100
        
        # Sharpe Ratio (مبسط)
        if len(trades) > 0:
            returns = [t['profit_loss'] for t in trades]
            sharpe = (np.mean(returns) / np.std(returns)) * np.sqrt(252) if np.std(returns) > 0 else 0
        else:
            sharpe = 0
        
        results = {
            'summary': {
                'total_trades': total_trades,
                'winning_trades': wins,
                'losing_trades': losses,
                'win_rate': round(win_rate, 2),
                'total_profit_loss': round(total_profit, 2),
                'avg_profit_per_trade': round(avg_profit, 3),
                'roi': round(roi, 2),
                'sharpe_ratio': round(sharpe, 2),
                'initial_capital': initial_capital,
                'final_capital': round(capital, 2)
            },
            'trades': trades[-20:],  # آخر 20 صفقة
            'performance_grade': self._grade_performance(win_rate, roi, sharpe)
        }
        
        self._print_results(results)
        
        return results
    
    def _simulate_analysis(self, df, investment, trade_type):
        """محاكاة التحليل على بيانات تاريخية"""
        try:
            # استخدام البيانات التاريخية فقط
            data_1m = df.tail(100)
            current_price = df.iloc[-1]['close']
            
            # تحليل مبسط للـ backtesting
            from src.technical_analysis import TechnicalAnalyzer
            
            analyzer = TechnicalAnalyzer(data_1m)
            indicators = analyzer.calculate_all_indicators()
            
            # حساب نقاط بسيط
            score = 0
            
            rsi = indicators.get('rsi', 50)
            if trade_type == "LONG":
                if rsi < 30:
                    score += 30
                elif rsi < 40:
                    score += 20
            else:
                if rsi > 70:
                    score += 30
                elif rsi > 60:
                    score += 20
            
            # تحديد التوصية
            if score >= 25:
                recommendation = "STRONG_BUY" if trade_type == "LONG" else "STRONG_SELL"
                success_rate = 85
            elif score >= 15:
                recommendation = "BUY" if trade_type == "LONG" else "SELL"
                success_rate = 75
            else:
                recommendation = "HOLD"
                success_rate = 50
            
            return {
                'recommendation': recommendation,
                'success_rate': success_rate,
                'current_price': current_price
            }
        except:
            return {'recommendation': 'HOLD', 'success_rate': 50, 'current_price': 0}
    
    def _grade_performance(self, win_rate, roi, sharpe):
        """تقييم الأداء"""
        if win_rate >= 80 and roi >= 50 and sharpe >= 2:
            return "A+ (ممتاز جداً)"
        elif win_rate >= 70 and roi >= 30 and sharpe >= 1.5:
            return "A (ممتاز)"
        elif win_rate >= 60 and roi >= 20 and sharpe >= 1:
            return "B+ (جيد جداً)"
        elif win_rate >= 50 and roi >= 10:
            return "B (جيد)"
        elif win_rate >= 40:
            return "C (مقبول)"
        else:
            return "D (ضعيف - يحتاج تحسين)"
    
    def _print_results(self, results):
        """طباعة النتائج"""
        print(f"\n{'='*80}")
        print(f"📊 نتائج Backtesting")
        print(f"{'='*80}")
        
        s = results['summary']
        print(f"\n💰 الأداء المالي:")
        print(f"   رأس المال الأولي: ${s['initial_capital']}")
        print(f"   رأس المال النهائي: ${s['final_capital']}")
        print(f"   إجمالي الربح/الخسارة: ${s['total_profit_loss']}")
        print(f"   العائد على الاستثمار (ROI): {s['roi']}%")
        
        print(f"\n📈 إحصائيات التداول:")
        print(f"   إجمالي الصفقات: {s['total_trades']}")
        print(f"   صفقات رابحة: {s['winning_trades']}")
        print(f"   صفقات خاسرة: {s['losing_trades']}")
        print(f"   نسبة النجاح: {s['win_rate']}%")
        print(f"   متوسط الربح/الصفقة: ${s['avg_profit_per_trade']}")
        
        print(f"\n⚡ مؤشرات الأداء:")
        print(f"   Sharpe Ratio: {s['sharpe_ratio']}")
        print(f"   التقييم: {results['performance_grade']}")
        
        print(f"\n{'='*80}\n")


backtest_engine = AdvancedBacktestEngine()

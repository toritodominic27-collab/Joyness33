import os
import io
import base64
from datetime import datetime
from flask import Flask, render_template, jsonify, request
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)

def get_joynes():
    from ai_core import JoynesAI
    if not hasattr(get_joynes, 'instance'):
        get_joynes.instance = JoynesAI()
    return get_joynes.instance


def generate_price_chart(prices, timestamps):
    try:
        plt.figure(figsize=(10, 4))
        plt.style.use('seaborn-v0_8-darkgrid')
        
        plt.plot(range(len(prices)), prices, color='#3b82f6', linewidth=2, marker='o', 
                markersize=4, markerfacecolor='#60a5fa', markeredgecolor='#3b82f6')
        
        plt.xlabel('Time', fontsize=12, fontweight='bold')
        plt.ylabel('Price (USDT)', fontsize=12, fontweight='bold')
        plt.title('BTC/USDT Price History (Last 50 Candles)', fontsize=14, fontweight='bold', pad=20)
        
        step = max(len(timestamps) // 10, 1)
        plt.xticks(range(0, len(timestamps), step), 
                  [timestamps[i] for i in range(0, len(timestamps), step)],
                  rotation=45)
        
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        
        img = io.BytesIO()
        plt.savefig(img, format='png', dpi=100, bbox_inches='tight', facecolor='white')
        img.seek(0)
        plt.close()
        
        chart_base64 = base64.b64encode(img.getvalue()).decode('utf-8')
        return f'data:image/png;base64,{chart_base64}'
    
    except Exception as e:
        print(f"Error generating chart: {e}")
        return None


@app.route('/')
def index():
    return render_template('dashboard.html')


@app.route('/api/data')
def get_data():
    try:
        joynes = get_joynes()
        analysis = joynes.get_full_analysis()
        
        if 'error' in analysis:
            return jsonify({'error': analysis['error']}), 500
        
        chart_url = None
        if analysis.get('price_history') and analysis['price_history']['prices']:
            chart_url = generate_price_chart(
                analysis['price_history']['prices'],
                analysis['price_history']['timestamps']
            )
        
        response_data = {
            'timestamp': analysis['timestamp'],
            'current_price': analysis['current_price'],
            'market_stats': analysis['market_stats'],
            'signal': analysis['signal']['signal'],
            'signal_strength': analysis['signal']['strength'],
            'ai_prediction': analysis['ai_prediction']['direction'],
            'ai_confidence': analysis['ai_prediction']['confidence'],
            'chart': chart_url,
            'indicators': {
                'rsi': round(analysis['indicators'].get('rsi', 0), 2) if analysis['indicators'] else 0,
                'macd': round(analysis['indicators'].get('macd', 0), 2) if analysis['indicators'] else 0,
                'macd_signal': round(analysis['indicators'].get('macd_signal', 0), 2) if analysis['indicators'] else 0
            }
        }
        
        return jsonify(response_data)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/assistant/chat', methods=['POST'])
def chat_with_assistant():
    """التحدث مع المساعد التفاعلي"""
    try:
        from trade_assistant import assistant
        
        data = request.get_json() or {}
        message = data.get('message', '')
        
        if not message:
            return jsonify({'error': 'الرجاء إدخال رسالة'}), 400
        
        response = assistant.process_message(message)
        
        return jsonify({
            'response': response,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/trades/open')
def get_open_trades():
    """الحصول على الصفقات المفتوحة"""
    try:
        from trade_database import trade_db
        trades = trade_db.get_open_trades()
        return jsonify({'trades': trades})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/trades/stats')
def get_trade_stats():
    """الحصول على إحصائيات التداول"""
    try:
        from trade_database import trade_db
        stats = trade_db.get_trade_statistics()
        return jsonify({'stats': stats})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/recommendation/<asset>')
def get_recommendation(asset):
    """الحصول على توصية تداول لعملة معينة"""
    try:
        from ai_trading_brain import trading_brain
        analysis = trading_brain.analyze(asset.upper())
        return jsonify(analysis)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/scalping/analyze', methods=['POST'])
def analyze_scalping():
    """تحليل فرصة سكالبينج"""
    try:
        from scalping_analyzer import scalping_analyzer
        
        data = request.get_json() or {}
        investment = float(data.get('investment', 2.0))
        trade_type = data.get('trade_type', 'LONG').upper()
        
        if investment < 1 or investment > 10000:
            return jsonify({'error': 'المبلغ يجب أن يكون بين 1 و 10000 دولار'}), 400
        
        if trade_type not in ['LONG', 'SHORT']:
            return jsonify({'error': 'نوع الصفقة يجب أن يكون LONG أو SHORT'}), 400
        
        analysis = scalping_analyzer.analyze_scalping_opportunity(investment, trade_type)
        
        return jsonify(analysis)
    
    except ValueError:
        return jsonify({'error': 'المبلغ المدخل غير صحيح'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/backtest', methods=['POST'])
def run_backtest():
    """تشغيل backtesting"""
    try:
        from backtesting_engine import backtest_engine
        
        data = request.get_json() or {}
        days = int(data.get('days', 7))
        trade_amount = float(data.get('trade_amount', 10))
        trade_type = data.get('trade_type', 'LONG').upper()
        
        results = backtest_engine.run_backtest(days, trade_amount, trade_type)
        
        return jsonify(results)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)

"""
ملف تجريبي لاختبار مساعد التداول التفاعلي
"""

from trade_assistant import assistant


def demo():
    """عرض تجريبي للمساعد"""
    print("=" * 80)
    print(" " * 25 + "🤖 مساعد التداول التفاعلي - Joynes")
    print("=" * 80)
    print()
    
    # أمثلة على الأسئلة
    test_messages = [
        "هل أشتري بيتكوين الآن؟",
        "دخلت عند 67500",
        "كم أربح لو خرجت الآن؟",
        "ايه صفقاتي؟",
        "احصائياتي",
    ]
    
    print("📝 أمثلة على الأسئلة التي يمكنك طرحها:\n")
    for i, msg in enumerate(test_messages, 1):
        print(f"{i}. {msg}")
    
    print("\n" + "-" * 80 + "\n")
    
    # وضع تفاعلي
    print("💬 اكتب سؤالك (أو 'خروج' للإنهاء):\n")
    
    while True:
        try:
            user_input = input("أنت: ").strip()
            
            if user_input.lower() in ['خروج', 'exit', 'quit', 'q']:
                print("\n👋 إلى اللقاء! تداول موفق!")
                break
            
            if not user_input:
                continue
            
            print("\n🤖 Joynes: ", end="")
            response = assistant.process_message(user_input)
            print(response)
            print("\n" + "-" * 80 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 إلى اللقاء!")
            break
        except Exception as e:
            print(f"\n❌ خطأ: {e}\n")


if __name__ == "__main__":
    demo()

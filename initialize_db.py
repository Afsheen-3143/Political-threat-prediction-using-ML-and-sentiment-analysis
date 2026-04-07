import sqlite3
import os

def create_database():
    conn = None  # Initialize to avoid UnboundLocalError
    try:
        # Remove existing file if corrupted
        if os.path.exists("signup.db"):
            os.remove("signup.db")
            print("Removed corrupted file")

        # Create new database
        conn = sqlite3.connect('signup.db')
        cursor = conn.cursor()

        # Create table (FIXED: Added comma after "password TEXT")
        cursor.execute('''
            CREATE TABLE info (
                user TEXT PRIMARY KEY,
                name TEXT,
                email TEXT UNIQUE,
                mobile TEXT,
                password TEXT,  -- Added comma here
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Verify creation
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='info'")
        result = cursor.fetchone()
        
        if result:
            print(f"Table created: {result[0]}")
            print(f"Database size: {os.path.getsize('signup.db')} bytes")
        else:
            print("Table creation failed")

        conn.commit()

    except Exception as e:
        print(f"Error: {str(e)}")
    finally:
        if conn:
            conn.close()

import sqlite3
import json
import os

DB_NAME = "benchmarks.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS results
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  model_repo TEXT,
                  model_file TEXT,
                  params_json TEXT,
                  tokens_per_sec REAL,
                  perplexity REAL,
                  vram_peak REAL,
                  ram_peak REAL,
                  device TEXT,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    
    # Simple migration: add 'device' column if it doesn't exist
    try:
        c.execute("ALTER TABLE results ADD COLUMN device TEXT")
    except sqlite3.OperationalError:
        pass # Column already exists
        
    conn.commit()
    conn.close()

def add_result(repo, filename, params, tps, ppl, vram, ram, device="Unknown"):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("""INSERT INTO results 
                 (model_repo, model_file, params_json, tokens_per_sec, perplexity, vram_peak, ram_peak, device) 
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
              (repo, filename, json.dumps(params), tps, ppl, vram, ram, device))
    conn.commit()
    conn.close()

def get_all_results():
    conn = sqlite3.connect(DB_NAME)
    # Using row_factory for dict-like access if needed, 
    # but pandas handles sqlite3 connections directly well.
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM results ORDER BY timestamp DESC")
    rows = c.fetchall()
    conn.close()
    return rows

def clear_results():
    conn = sqlite3.connect(DB_NAME)
    conn.execute("DELETE FROM results")
    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
    print("Database initialized.")

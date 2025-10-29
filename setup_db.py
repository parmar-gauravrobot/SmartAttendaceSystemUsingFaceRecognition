# from pymongo import MongoClient
# from flask_bcrypt import generate_password_hash

 

# client = MongoClient(MONGO_URI)
# db = client.get_database()
# admin_collection = db.admin

#     # Check if admin exists
# if admin_collection.count_documents({}) == 0:
#   hashed_password = generate_password_hash("password123").decode('utf-8')
#   admin_collection.insert_one({"username": "admin", "password": hashed_password})
#   print("Admin user 'admin' created with password 'password123'.")
# else:
#   print("Admin user already exists.")
# client.close()

import os
from dotenv import load_dotenv
from pymongo import MongoClient
from flask_bcrypt import generate_password_hash

# --- Load environment variables ---
load_dotenv()
mongo_uri = os.getenv('MONGO_URI')

# --- Check if MONGO_URI is loaded ---
if not mongo_uri:
    raise ValueError("MONGO_URI not found in environment variables. Check your .env file.")

# --- Connect to MongoDB ---
try:
    client = MongoClient(mongo_uri)
    # Verify connection
    client.admin.command('ismaster')
    print("MongoDB connection successful!")
    db = client.get_database() # Get default database from URI or specify one
except Exception as e:
    print(f"MongoDB connection failed: {e}")
    # Exit or handle error appropriately if connection fails
    exit()

# --- Check/Create Admin User ---
admin_collection = db.admin # Assuming your admin collection is named 'admin'

try:
    if admin_collection.count_documents({}) == 0:
        hashed_password = generate_password_hash("password123").decode('utf-8')
        admin_collection.insert_one({"username": "admin", "password": hashed_password})
        print("Admin user 'admin' created with password 'password123'.")
    else:
        print("Admin user already exists.")
except Exception as e:
    print(f"Error accessing or modifying admin collection: {e}")
finally:
    # --- Close the connection ---
    # It's generally better practice to manage connections within the functions
    # where they are used, or use a connection pool, rather than opening
    # and closing globally like this. But keeping your structure for now.
    if client:
        client.close()
        print("MongoDB connection closed.")

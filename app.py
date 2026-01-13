from flask import Flask, request, render_template, redirect, url_for, session, jsonify, send_file
from pymongo import MongoClient
from bson.objectid import ObjectId
from diffusers import StableDiffusionPipeline
import torch
from PIL import Image
import io
import base64
import datetime
import os
import zipfile
from werkzeug.utils import secure_filename
from collections import Counter
import numpy as np
from io import BytesIO
import requests
try:
    from transformers import CLIPProcessor, CLIPModel
except ImportError:
    print("Installing transformers library for image classification...")
    import subprocess
    subprocess.check_call(["pip", "install", "transformers"])
    from transformers import CLIPProcessor, CLIPModel

app = Flask(__name__, template_folder='templates')
app.secret_key = 'your_secret_key'

# MongoDB setup
client = MongoClient("mongodb://localhost:27017/")
db = client["designgen"]
users_collection = db["users"]
designs_collection = db["designs"]
settings_collection = db["settings"]

# Load Stable Diffusion model (CPU mode)
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)
pipe.to("cpu")

# Initialize CLIP model for image classification
print("Loading CLIP model for image validation...")
clip_model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32",
    use_safetensors=True
)
clip_processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)

clip_model.to("cpu")

def resize_image(image, max_size=384):
    image.thumbnail((max_size, max_size))
    return image

def is_room_image(image):
    """
    Check if the uploaded image contains a room using CLIP model.
    Returns (is_room, confidence_score)
    """
    # Define room-related and non-room categories for classification
    categories = [
        "a bedroom", "a living room", "a kitchen", "a bathroom", "a dining room", "an office room", "an interior space",
        "a person", "a car", "a landscape", "food", "a pet", "a selfie", "abstract art"
    ]
    
    # Process the image for CLIP
    inputs = clip_processor(
        text=categories, 
        images=image, 
        return_tensors="pt", 
        padding=True
    )
    
    # Get model prediction
    with torch.no_grad():
        outputs = clip_model(**inputs)
        logits_per_image = outputs.logits_per_image
        probs = logits_per_image.softmax(dim=1)[0]
    
    # Get the probabilities for each category
    results = {cat: float(prob) for cat, prob in zip(categories, probs)}
    
    # Check if any room category has high probability
    room_categories = ["a bedroom", "a living room", "a kitchen", "a bathroom", "a dining room", "an office room", "an interior space"]
    
    # Sum probabilities of room categories
    room_prob = sum(results[cat] for cat in room_categories)
    
    # Return result and confidence
    is_room = room_prob > 0.5  # Threshold can be adjusted
    
    return is_room, room_prob

def get_default_settings():
    return {
        "dark_mode": False,
        "auto_save": True,
        "image_quality": "medium",
        "language": "en",
        "ai_settings": {
            "inference_steps": 10,
            "guidance_scale": 7.5,
            "negative_prompt": False
        },
        "privacy": {
            "save_history": True,
            "analytics": True,
            "session_timeout": False
        },
        "export": {
            "format": "jpeg",
            "resolution": "medium",
            "watermark": True
        }
    }

def get_user_settings(username):
    settings = settings_collection.find_one({"username": username})
    if not settings:
        # Create default settings
        default_settings = get_default_settings()
        default_settings["username"] = username
        settings_collection.insert_one(default_settings)
        return default_settings
    return settings

def get_user_stats(username):
    # Get user designs
    designs = list(designs_collection.find({"username": username}))
    
    if not designs:
        return {
            "total_designs": 0,
            "this_month": 0,
            "favorite_room": "N/A",
            "favorite_theme": "N/A",
            "recent_designs": []
        }
    
    # Calculate statistics
    total_designs = len(designs)
    
    # Calculate this month's designs
    current_month = datetime.datetime.now().month
    current_year = datetime.datetime.now().year
    this_month = sum(1 for design in designs 
                    if design["created_at"].month == current_month 
                    and design["created_at"].year == current_year)
    
    # Get favorite room type and theme
    room_types = [design["room_type"] for design in designs]
    themes = [design["theme"] for design in designs]
    
    favorite_room = Counter(room_types).most_common(1)[0][0].title() if room_types else "N/A"
    favorite_theme = Counter(themes).most_common(1)[0][0].title() if themes else "N/A"
    
    # Get recent designs (last 5)
    recent_designs = sorted(designs, key=lambda x: x["created_at"], reverse=True)[:5]
    recent_designs_formatted = []
    
    for design in recent_designs:
        recent_designs_formatted.append({
            "room_type": design["room_type"],
            "theme": design["theme"],
            "date": design["created_at"].strftime("%b %d, %Y")
        })
    
    return {
        "total_designs": total_designs,
        "this_month": this_month,
        "favorite_room": favorite_room,
        "favorite_theme": favorite_theme,
        "recent_designs": recent_designs_formatted
    }

def get_profile_pic_url(username):
    # Get user data
    user = users_collection.find_one({"username": username})
    
    # Check if user has a profile picture in MongoDB
    if user and 'profile_pic_data' in user and user['profile_pic_data']:
        return f"data:image/jpeg;base64,{user['profile_pic_data']}"
    else:
        # Use a default profile picture
        return "/static/images/default-profile.jpg"

@app.route('/')
def home():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    # Get user settings for dark mode
    settings = get_user_settings(session['username'])
    
    # Get profile picture URL
    profile_pic_url = get_profile_pic_url(session['username'])
    
    return render_template('index.html', 
                          settings=settings,
                          profile_pic_url=profile_pic_url)

@app.route('/generate', methods=['POST'])
def generate_design():
    if 'username' not in session:
        return redirect(url_for('login'))

    if 'image' not in request.files:
        return "<h3>No image uploaded</h3>", 400

    image = Image.open(request.files['image']).convert("RGB")
    
    # Check if the uploaded image is a room
    is_room, room_confidence = is_room_image(image)
    
    if not is_room:
        return f"""<h3>Image Validation Failed</h3>
                <p>The uploaded image doesn't appear to be an interior room (confidence: {room_confidence:.2f}).</p>
                <p>Please upload an image of a room you'd like to redesign.</p>
                <a href='/' style='color: #6c63ff; text-decoration: none; display: inline-block; margin-top: 10px; 
                padding: 8px 16px; background: rgba(108, 99, 255, 0.1); border-radius: 8px;'>Try Again</a>""", 400
    
    # Resize image for processing
    image = resize_image(image)
    theme = request.form.get('theme', 'modern')
    room_type = request.form.get('room_type', 'bedroom')
    prompt = f"{theme} {room_type} interior design, aesthetic and cozy style"

    # Get user settings for generation quality
    settings = get_user_settings(session['username'])
    ai_settings = settings.get('ai_settings', {})
    
    # Adjust inference steps based on settings
    inference_steps = 10  # Default
    if ai_settings.get('inference_steps'):
        inference_steps = int(ai_settings.get('inference_steps'))
    
    # Adjust guidance scale if set
    guidance_scale = 7.5  # Default
    if ai_settings.get('guidance_scale'):
        guidance_scale = float(ai_settings.get('guidance_scale'))
    
    generated_image = pipe(
        prompt=prompt, 
        num_inference_steps=inference_steps,
        guidance_scale=guidance_scale
    ).images[0]

    # Save image to bytes for MongoDB storage and HTML display
    img_io = io.BytesIO()
    generated_image.save(img_io, 'JPEG')
    img_io.seek(0)
    img_data = img_io.getvalue()
    img_base64 = base64.b64encode(img_data).decode("utf-8")
    
    # Store in MongoDB
    design_doc = {
        "username": session['username'],
        "theme": theme,
        "room_type": room_type,
        "prompt": prompt,
        "image_data": img_base64,
        "created_at": datetime.datetime.now()
    }
    designs_collection.insert_one(design_doc)

    image_html = f'<img src="data:image/jpeg;base64,{img_base64}" alt="Generated Design">'
    return f"""<h3>Generated Design ({room_type.title()} - {theme.title()} Style):</h3>
               <div id='output'>{image_html}</div>
               <div style='margin-top: 20px; text-align: center;'>
                 <p>Design saved to your collection!</p>
                 <a href='/my-designs' style='color: #6c63ff; text-decoration: none; display: inline-block; margin-top: 10px; 
                 padding: 8px 16px; background: rgba(108, 99, 255, 0.1); border-radius: 8px;'>View all my designs</a>
               </div>"""

@app.route('/my-designs')
def my_designs():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    # Fetch user's designs from the database
    designs = list(designs_collection.find({"username": session['username']}).sort("created_at", -1))
    
    # Get user settings for dark mode
    settings = get_user_settings(session['username'])
    
    return render_template('my_designs.html', designs=designs, settings=settings)

@app.route('/delete-design/<design_id>', methods=['POST'])
def delete_design(design_id):
    if 'username' not in session:
        return redirect(url_for('login'))
    
    # Verify the design belongs to the current user before deleting
    design = designs_collection.find_one({"_id": ObjectId(design_id)})
    
    if not design or design["username"] != session['username']:
        return jsonify({"success": False, "message": "Design not found or unauthorized"}), 403
    
    # Delete the design
    designs_collection.delete_one({"_id": ObjectId(design_id)})
    
    return jsonify({"success": True})

@app.route('/profile')
def profile():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    # Get user data
    user = users_collection.find_one({"username": session['username']})
    
    # Get user statistics
    stats = get_user_stats(session['username'])
    
    # Get user settings for dark mode
    settings = get_user_settings(session['username'])
    
    # Check if user has a profile picture in MongoDB
    if 'profile_pic_data' in user and user['profile_pic_data']:
        profile_pic_url = f"data:image/jpeg;base64,{user['profile_pic_data']}"
    else:
        # Use a default profile picture
        profile_pic_url = "/static/images/default-profile.jpg"
    
    # Create a complete user object for the template
    user_data = {
        "username": user["username"],
        "display_name": user.get("display_name", user["username"]),
        "email": user.get("email", "")
    }
    
    return render_template('profile.html', 
                          user=user_data,
                          stats=stats,
                          settings=settings,
                          profile_pic_url=profile_pic_url)

@app.route('/settings')
def settings():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    # Get user settings
    user_settings = get_user_settings(session['username'])
    
    # Extract settings for the template
    settings_data = {
        "dark_mode": user_settings.get("dark_mode", False),
        "auto_save": user_settings.get("auto_save", True),
        "image_quality": user_settings.get("image_quality", "medium"),
        "language": user_settings.get("language", "en")
    }
    
    return render_template('settings.html', settings=settings_data)

@app.route('/update-profile', methods=['POST'])
def update_profile():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    display_name = request.form.get('display_name')
    email = request.form.get('email')
    
    # Create update data dictionary
    update_data = {
        "display_name": display_name,
        "email": email
    }
    
    # Handle profile picture upload if present
    if 'profile_pic' in request.files:
        profile_pic = request.files['profile_pic']
        if profile_pic.filename != '':
            # Read and resize the image
            img = Image.open(profile_pic)
            img.thumbnail((300, 300))  # Resize for efficient storage
            
            # Convert to base64 for MongoDB storage
            img_io = io.BytesIO()
            img.save(img_io, 'JPEG')
            img_io.seek(0)
            img_base64 = base64.b64encode(img_io.getvalue()).decode('utf-8')
            
            # Add to update data
            update_data["profile_pic_data"] = img_base64
    
    # Update user data in MongoDB
    users_collection.update_one(
        {"username": session['username']},
        {"$set": update_data}
    )
    
    return redirect(url_for('profile'))

@app.route('/update-password', methods=['POST'])
def update_password():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    current_password = request.form.get('current_password')
    new_password = request.form.get('new_password')
    confirm_password = request.form.get('confirm_password')
    
    # Verify current password
    user = users_collection.find_one({"username": session['username'], "password": current_password})
    
    if not user:
        # Flash message in real app
        return redirect(url_for('profile'))
    
    if new_password != confirm_password:
        # Flash message in real app
        return redirect(url_for('profile'))
    
    # Update password
    users_collection.update_one(
        {"username": session['username']},
        {"$set": {"password": new_password}}
    )
    
    # Flash success message in real app
    return redirect(url_for('profile'))

@app.route('/update-settings', methods=['POST'])
def update_app_settings():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    dark_mode = 'dark_mode' in request.form
    auto_save = 'auto_save' in request.form
    image_quality = request.form.get('image_quality', 'medium')
    language = request.form.get('language', 'en')
    
    # Update settings
    settings_collection.update_one(
        {"username": session['username']},
        {"$set": {
            "dark_mode": dark_mode,
            "auto_save": auto_save,
            "image_quality": image_quality,
            "language": language
        }},
        upsert=True
    )
    
    return redirect(url_for('settings'))

@app.route('/export-designs/<format>')
def export_designs(format):
    if 'username' not in session:
        return redirect(url_for('login'))
    
    # Verify format is valid
    if format not in ['jpeg', 'png', 'pdf', 'zip']:
        return "Invalid export format", 400
    
    # Get designs from MongoDB
    designs = list(designs_collection.find({"username": session['username']}))
    
    if not designs:
        return "No designs to export", 404
    
    # Create a memory buffer for the ZIP file
    memory_file = io.BytesIO()
    
    with zipfile.ZipFile(memory_file, 'w') as zipf:
        for i, design in enumerate(designs):
            # Decode base64 image from MongoDB
            img_data = base64.b64decode(design['image_data'])
            img = Image.open(io.BytesIO(img_data))
            
            # Determine file format
            if format == 'png':
                ext = '.png'
                save_format = 'PNG'
            elif format == 'pdf':
                ext = '.pdf'
                save_format = 'PDF'
            else:  # jpeg or zip (default to jpeg for zip)
                ext = '.jpg'
                save_format = 'JPEG'
            
            # Create filename
            img_filename = f"{design['room_type']}_{design['theme']}_{i}{ext}"
            
            # Save image to memory buffer
            img_buffer = io.BytesIO()
            img.save(img_buffer, save_format)
            img_buffer.seek(0)
            
            # Add to ZIP file directly from memory
            zipf.writestr(img_filename, img_buffer.getvalue())
    
    # Reset file pointer
    memory_file.seek(0)
    
    # Create filename for download
    zip_filename = f"{session['username']}_designs" + (f"_{format}" if format != 'zip' else "") + ".zip"
    
    # Return the ZIP file from memory
    return send_file(
        memory_file,
        mimetype='application/zip',
        as_attachment=True,
        download_name=zip_filename
    )

@app.route('/delete-account', methods=['GET'])
def delete_account():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    username = session['username']
    
    # Delete user designs
    designs_collection.delete_many({"username": username})
    
    # Delete user settings
    settings_collection.delete_one({"username": username})
    
    # Delete user account
    users_collection.delete_one({"username": username})
    
    # Clear session
    session.clear()
    
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = users_collection.find_one({"username": username, "password": password})
        if user:
            session['username'] = username
            return redirect(url_for('home'))
        else:
            return "<h3>Invalid credentials</h3>"
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if users_collection.find_one({"username": username}):
            return "<h3>Username already exists</h3>"
        result = users_collection.insert_one({
            "username": username, 
            "password": password,
            "joined_at": datetime.datetime.now()
        })
        print("Inserted user ID:", result.inserted_id)  # Debug output
        
        # Initialize default settings
        get_user_settings(username)
        
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

@app.route('/download-design/<design_id>/<format>')
def download_design(design_id, format):
    if 'username' not in session:
        return redirect(url_for('login'))
    
    # Get the design from MongoDB
    design = designs_collection.find_one({"_id": ObjectId(design_id)})
    
    if not design or design["username"] != session['username']:
        return "Design not found or unauthorized", 403
    
    # Decode the base64 image from MongoDB
    img_data = base64.b64decode(design['image_data'])
    img = Image.open(io.BytesIO(img_data))
    
    # Create a byte stream for the response
    img_io = io.BytesIO()
    
    # Default to JPEG format
    mime_type = 'image/jpeg'
    img.save(img_io, 'JPEG')
    
    img_io.seek(0)
    
    # Generate filename
    filename = f"{design['room_type']}_{design['theme']}_{design_id}.jpg"
    
    # Return the file
    return send_file(
        img_io,
        mimetype=mime_type,
        as_attachment=True,
        download_name=filename
    )

if __name__ == '__main__':
    app.run(debug=True, port=5000)
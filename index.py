import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd
from PIL import Image, ImageTk  # Add this import
from model import preprocess_data, train_model, plot_correlation, show_classification_report, predict_unseen, plot_graphs, label_encoders

app = tk.Tk()
app.title("Rain Prediction System")
app.geometry("1400x900")
app.config(bg="#ffffff")  # Pure white background
app.state('zoomed')

# Enhanced Professional Color Theme
PRIMARY_COLOR = "#0056B3"      # Deep Blue
SECONDARY_COLOR = "#ffffff"    # Pure White
ACCENT_COLOR = "#3399FF"       # Lighter Blue
TEXT_COLOR = "#2C3E50"         # Dark Blue-Grey
LIGHT_TEXT = "#5A6C7D"         # Light Blue-Grey
HOVER_COLOR = "#004494"        # Darker Blue for hover
BORDER_COLOR = "#E5E5E5"
CARD_BG = "#FAFAFA"
SUCCESS_COLOR = "#28A745"
WARNING_COLOR = "#FFC107"

uploaded_df = None
unseen_inputs = {}
target_column_var = tk.StringVar()
algorithm_var = tk.StringVar(value="Logistic Regression")
graph_type_var = tk.StringVar(value="Correlation Heatmap")

# Enhanced Navigation Bar
nav_frame = tk.Frame(app, bg=PRIMARY_COLOR, height=90)
nav_frame.pack(fill='x')
nav_frame.pack_propagate(False)

# Logo and Brand Section
brand_frame = tk.Frame(nav_frame, bg=PRIMARY_COLOR)
brand_frame.pack(side='left', padx=30, pady=15)

# Professional Logo
logo_label = tk.Label(brand_frame, text="☁"
, font=("Segoe UI", 32), bg=PRIMARY_COLOR, fg=SECONDARY_COLOR)
logo_label.pack(side='left')

# Brand Name with Tagline
brand_text_frame = tk.Frame(brand_frame, bg=PRIMARY_COLOR)
brand_text_frame.pack(side='left', padx=20)

name_label = tk.Label(brand_text_frame, text="Rain Predictor", 
                     font=("Segoe UI", 22, "bold"), bg=PRIMARY_COLOR, fg=SECONDARY_COLOR)
name_label.pack(anchor='w')

tagline_label = tk.Label(brand_text_frame, text="Rainfall Analytics", 
                        font=("Segoe UI", 8), bg=PRIMARY_COLOR, fg=SECONDARY_COLOR)
tagline_label.pack(anchor='w')

# Enhanced Navigation Buttons
nav_buttons_frame = tk.Frame(nav_frame, bg=PRIMARY_COLOR)
nav_buttons_frame.pack(side='right', padx=40, pady=15)

pages = {}

def show_page(name):
    for page in pages.values():
        page.pack_forget()
    pages[name].pack(fill='both', expand=True)
    
    # Update navigation button states
    for btn in nav_buttons:
        btn.config(bg=PRIMARY_COLOR, fg=SECONDARY_COLOR, relief='flat', 
                  font=("Segoe UI", 12, "normal"))
    
    # Highlight current page button
    for btn in nav_buttons:
        if btn.cget('text') == name:
            btn.config(bg=SECONDARY_COLOR, fg=PRIMARY_COLOR, relief='flat',
                      font=("Segoe UI", 12, "bold"))

nav_buttons = []
nav_items = [
    ("Home", "🏠"), ("About", "ℹ"), ("Prediction", "🔬"), ("Contact", "📞")
]

for text, icon in nav_items:
    def callback(t=text): 
        show_page(t)
    
    btn = tk.Button(nav_buttons_frame, text=f"{icon} {text}", 
                   fg=SECONDARY_COLOR, bg=PRIMARY_COLOR, 
                   font=("Segoe UI", 12, "normal"), bd=0, padx=25, pady=10,
                   activebackground=HOVER_COLOR, activeforeground=SECONDARY_COLOR,
                   cursor="hand2", command=callback)
    btn.pack(side='left', padx=8)
    nav_buttons.append(btn)

# Professional Main Container
container = tk.Frame(app, bg=SECONDARY_COLOR)
container.pack(fill='both', expand=True)

# Initialize Page Frames
for page_name, _ in nav_items:
    frame = tk.Frame(container, bg=SECONDARY_COLOR)
    frame.pack(fill="both", expand=True)
    frame.pack_forget()
    pages[page_name] = frame
# HOME PAGE
home_frame = pages["Home"]

# Load and resize the image to match the screen
bg_image = Image.open("rain.jpg")  # Replace with your image filename
bg_image = bg_image.resize(
    (app.winfo_screenwidth(), app.winfo_screenheight()),
    Image.Resampling.LANCZOS
)
bg_photo = ImageTk.PhotoImage(bg_image)

# Set the image as background
bg_label = tk.Label(home_frame, image=bg_photo)
bg_label.image = bg_photo  # Prevent garbage collection
bg_label.place(relx=0, rely=0, relwidth=1, relheight=1)
# ABOUT PAGE
# ENHANCED ABOUT PAGE - Replace the existing about page section with this code

# Fixed About Section with proper canvas implementation
about_content = tk.Frame(pages["About"], bg=SECONDARY_COLOR)
about_content.pack(expand=True, fill='both')

# Create main container with canvas for scrolling
canvas_container = tk.Frame(about_content, bg=SECONDARY_COLOR)
canvas_container.pack(fill='both', expand=True)

# Create canvas and scrollbar
about_canvas = tk.Canvas(canvas_container, bg=SECONDARY_COLOR, highlightthickness=0)
scrollbar = tk.Scrollbar(canvas_container, orient="vertical", command=about_canvas.yview)
scrollable_frame = tk.Frame(about_canvas, bg=SECONDARY_COLOR)

scrollable_frame.bind(
    "<Configure>",
    lambda e: about_canvas.configure(scrollregion=about_canvas.bbox("all"))
)

about_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
about_canvas.configure(yscrollcommand=scrollbar.set)

# Pack canvas and scrollbar
about_canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

# Hero Section with Professional Banner
hero_banner = tk.Frame(scrollable_frame, bg=PRIMARY_COLOR, height=120)
hero_banner.pack(fill='x')
hero_banner.pack_propagate(False)

hero_inner = tk.Frame(hero_banner, bg=PRIMARY_COLOR)
hero_inner.pack(expand=True, pady=20)

# Modern hero title
tk.Label(hero_inner, text="About Rain Predictor", 
         font=("Helvetica", 28, "bold"), 
         bg=PRIMARY_COLOR, fg=SECONDARY_COLOR).pack()

hero_subtitle = "Advanced Machine Learning for Weather Intelligence"
tk.Label(hero_inner, text=hero_subtitle,
         font=("Helvetica", 13), 
         bg=PRIMARY_COLOR, fg="#E6F3FF").pack(pady=(5, 0))

# Main content container with padding
main_about = tk.Frame(scrollable_frame, bg=SECONDARY_COLOR)
main_about.pack(fill='both', expand=True, padx=60, pady=40)

# Project Overview Card
overview_card = tk.Frame(main_about, bg="white", relief='flat', bd=0,
                        highlightbackground="#E8F4FD", highlightthickness=2)
overview_card.pack(fill='x', pady=(0, 30))

# Card header with icon
overview_header = tk.Frame(overview_card, bg="#F8FAFE", height=60)
overview_header.pack(fill='x')
overview_header.pack_propagate(False)

header_content = tk.Frame(overview_header, bg="#F8FAFE")
header_content.pack(expand=True, pady=15)

tk.Label(header_content, text="🌧️", font=("Segoe UI Emoji", 20), 
         bg="#F8FAFE", fg=PRIMARY_COLOR).pack(side='left', padx=(30, 10))
tk.Label(header_content, text="Project Overview", 
         font=("Helvetica", 18, "bold"), 
         bg="#F8FAFE", fg=PRIMARY_COLOR).pack(side='left')

# Card content
overview_content = tk.Frame(overview_card, bg="white")
overview_content.pack(fill='both', expand=True, padx=30, pady=25)

overview_text = """Our Rain Prediction System leverages cutting-edge machine learning algorithms to provide accurate weather forecasting capabilities. Built with Python and advanced data science libraries, this application offers comprehensive analysis tools for meteorological data.

The system integrates multiple ML models including Logistic Regression, Random Forest, SVM, and Neural Networks, ensuring robust predictions across diverse weather patterns and geographical regions."""

overview_label = tk.Label(overview_content, text=overview_text, 
                         font=("Helvetica", 12), bg="white", fg="#2C3E50",
                         wraplength=800, justify='left', anchor='w')
overview_label.pack(fill='x')

# Key Features Grid
features_card = tk.Frame(main_about, bg="white", relief='flat', bd=0,
                        highlightbackground="#E8F4FD", highlightthickness=2)
features_card.pack(fill='x', pady=(0, 30))

# Features header
features_header = tk.Frame(features_card, bg="#F8FAFE", height=60)
features_header.pack(fill='x')
features_header.pack_propagate(False)

features_header_content = tk.Frame(features_header, bg="#F8FAFE")
features_header_content.pack(expand=True, pady=15)

tk.Label(features_header_content, text="⚡", font=("Segoe UI Emoji", 20), 
         bg="#F8FAFE", fg=PRIMARY_COLOR).pack(side='left', padx=(30, 10))
tk.Label(features_header_content, text="Key Features", 
         font=("Helvetica", 18, "bold"), 
         bg="#F8FAFE", fg=PRIMARY_COLOR).pack(side='left')

# Features grid content
features_content = tk.Frame(features_card, bg="white")
features_content.pack(fill='both', expand=True, padx=30, pady=25)

# Configure grid
features_content.grid_columnconfigure(0, weight=1)
features_content.grid_columnconfigure(1, weight=1)

# Feature items
features_list = [
    ("🤖 Multiple ML Algorithms", "Six different algorithms for optimal accuracy"),
    ("📊 Data Visualization", "Interactive charts and correlation analysis"),
    ("🔄 Data Processing", "Automated preprocessing and feature engineering"),
    ("📈 Performance Metrics", "Comprehensive model evaluation and reporting"),
    ("🎯 Real-time Prediction", "Instant predictions for new weather data"),
    ("💾 File Support", "CSV and Excel data import capabilities")
]

for i, (title, description) in enumerate(features_list):
    row = i // 2
    col = i % 2
    
    feature_frame = tk.Frame(features_content, bg="white")
    feature_frame.grid(row=row, column=col, sticky='w', padx=(0, 40), pady=8)
    
    tk.Label(feature_frame, text=title, font=("Helvetica", 11, "bold"), 
             bg="white", fg=PRIMARY_COLOR, anchor='w').pack(fill='x')
    tk.Label(feature_frame, text=description, font=("Helvetica", 10), 
             bg="white", fg="#5A6C7D", anchor='w').pack(fill='x', pady=(2, 0))

# Technology Stack Card
tech_card = tk.Frame(main_about, bg="white", relief='flat', bd=0,
                    highlightbackground="#E8F4FD", highlightthickness=2)
tech_card.pack(fill='both', expand=True)

# Tech header
tech_header = tk.Frame(tech_card, bg="#F8FAFE", height=60)
tech_header.pack(fill='x')
tech_header.pack_propagate(False)

tech_header_content = tk.Frame(tech_header, bg="#F8FAFE")
tech_header_content.pack(expand=True, pady=15)

tk.Label(tech_header_content, text="🛠️", font=("Segoe UI Emoji", 20), 
         bg="#F8FAFE", fg=PRIMARY_COLOR).pack(side='left', padx=(30, 10))
tk.Label(tech_header_content, text="Technology Stack", 
         font=("Helvetica", 18, "bold"), 
         bg="#F8FAFE", fg=PRIMARY_COLOR).pack(side='left')

# Tech content with horizontal layout using pack
tech_content = tk.Frame(tech_card, bg="white")
tech_content.pack(fill='both', expand=True, padx=30, pady=25)

# Tech categories
tech_categories = [
    ("Core Technologies", [
        "Python 3.8+",
        "Scikit-learn",
        "Pandas & NumPy",
        "Matplotlib & Seaborn"
    ]),
    ("Machine Learning", [
        "Logistic Regression",
        "Random Forest",
        "Support Vector Machine",
        "K-Nearest Neighbors"
    ]),
    ("Interface & Tools", [
        "Tkinter GUI",
        "PIL (Image Processing)",
        "CSV Data Support",
        "Interactive Visualization"
    ])
]

# Create horizontal container for tech categories
tech_columns_container = tk.Frame(tech_content, bg="white")
tech_columns_container.pack(fill='both', expand=True)

for col, (category, items) in enumerate(tech_categories):
    category_frame = tk.Frame(tech_columns_container, bg="white")
    category_frame.pack(side='left', fill='both', expand=True, padx=(0, 20))
    
    # Category title
    tk.Label(category_frame, text=category, font=("Helvetica", 12, "bold"), 
             bg="white", fg=PRIMARY_COLOR, anchor='w').pack(fill='x', pady=(0, 8))
    
    # Category items
    for item in items:
        item_frame = tk.Frame(category_frame, bg="white")
        item_frame.pack(fill='x', pady=2)
        
        tk.Label(item_frame, text="•", font=("Helvetica", 10), 
                bg="white", fg=ACCENT_COLOR).pack(side='left', padx=(0, 5))
        tk.Label(item_frame, text=item, font=("Helvetica", 10), 
                bg="white", fg="#2C3E50", anchor='w').pack(side='left')

# Bottom accent bar
accent_bar = tk.Frame(scrollable_frame, bg=ACCENT_COLOR, height=4)
accent_bar.pack(fill='x')
accent_bar.pack_propagate(False)

# Enable mouse wheel scrolling
def _on_mousewheel(event):
    about_canvas.yview_scroll(int(-1*(event.delta/120)), "units")

about_canvas.bind_all("<MouseWheel>", _on_mousewheel)



# CONTACT PAGE
# ENHANCED CONTACT PAGE - Replace the existing contact page section with this code

# CONTACT PAGE
contact_content = tk.Frame(pages["Contact"], bg=SECONDARY_COLOR)
contact_content.pack(expand=True, fill='both')

# Hero Section with Gradient Effect
hero_frame = tk.Frame(contact_content, bg=PRIMARY_COLOR, height=180)
hero_frame.pack(fill='x')
hero_frame.pack_propagate(False)

# Hero content centered
hero_inner = tk.Frame(hero_frame, bg=PRIMARY_COLOR)
hero_inner.pack(expand=True, fill='both')

# Main title with modern styling
title_frame = tk.Frame(hero_inner, bg=PRIMARY_COLOR)
title_frame.pack(expand=True, pady=30)

tk.Label(title_frame, text="Get In Touch", 
         font=("Helvetica", 36, "bold"), 
         bg=PRIMARY_COLOR, fg=SECONDARY_COLOR).pack()

subtitle_text = "We're here to help you succeed with advanced rain prediction technology"
tk.Label(title_frame, text=subtitle_text,
         font=("Helvetica", 14), 
         bg=PRIMARY_COLOR, fg="#E6F3FF").pack(pady=(5, 0))

# Main Content Area
main_content = tk.Frame(contact_content, bg=SECONDARY_COLOR)
main_content.pack(fill='both', expand=True, padx=40, pady=40)

# Three-column layout
columns_frame = tk.Frame(main_content, bg=SECONDARY_COLOR)
columns_frame.pack(fill='both', expand=True)

# Configure columns
columns_frame.grid_columnconfigure(0, weight=1, uniform="column")
columns_frame.grid_columnconfigure(1, weight=1, uniform="column") 
columns_frame.grid_columnconfigure(2, weight=1, uniform="column")

# COLUMN 1: Contact Information
contact_info_frame = tk.Frame(columns_frame, bg="white", relief='solid', bd=1, 
                             highlightbackground="#E8F4FD", highlightthickness=2)
contact_info_frame.grid(row=0, column=0, sticky='nsew', padx=(0, 15), pady=10)

# Contact Info Header
info_header = tk.Frame(contact_info_frame, bg="#F0F8FF", height=60)
info_header.pack(fill='x')
info_header.pack_propagate(False)

tk.Label(info_header, text="📞", font=("Segoe UI Emoji", 24), 
         bg="#F0F8FF", fg=PRIMARY_COLOR).pack(pady=8)
tk.Label(info_header, text="Contact Information", 
         font=("Helvetica", 16, "bold"), 
         bg="#F0F8FF", fg=PRIMARY_COLOR).pack()

# Contact Details
contact_details_frame = tk.Frame(contact_info_frame, bg="white")
contact_details_frame.pack(fill='both', expand=True, padx=25, pady=20)

contact_items = [
    ("📧", "Email Support", "support@rainpredictor.ai", "24/7 Technical Support"),
    ("📞", "Phone Support", "+91-80-4567-8900", "Mon-Fri: 9 AM - 6 PM IST"),
    ("💬", "Live Chat", "Available on website", "Instant assistance online"),
    ("📍", "Headquarters", "Electronic City, Bengaluru", "Karnataka, India - 560100")
]

for icon, title, detail, description in contact_items:
    item_frame = tk.Frame(contact_details_frame, bg="white")
    item_frame.pack(fill='x', pady=12)
    
    # Icon and title row
    title_row = tk.Frame(item_frame, bg="white")
    title_row.pack(fill='x')
    
    tk.Label(title_row, text=icon, font=("Segoe UI Emoji", 16), 
             bg="white", fg=PRIMARY_COLOR).pack(side='left', padx=(0, 8))
    tk.Label(title_row, text=title, font=("Helvetica", 12, "bold"), 
             bg="white", fg=PRIMARY_COLOR).pack(side='left')
    
    # Detail and description
    tk.Label(item_frame, text=detail, font=("Helvetica", 11, "bold"), 
             bg="white", fg="#2C3E50", anchor='w').pack(fill='x', pady=(2, 0))
    tk.Label(item_frame, text=description, font=("Helvetica", 10), 
             bg="white", fg="#7F8C8D", anchor='w').pack(fill='x')

# COLUMN 2: Quick Contact Form
form_frame = tk.Frame(columns_frame, bg="white", relief='solid', bd=1,
                     highlightbackground="#E8F4FD", highlightthickness=2)
form_frame.grid(row=0, column=1, sticky='nsew', padx=7, pady=10)

# Form Header
form_header = tk.Frame(form_frame, bg="#F0F8FF", height=60)
form_header.pack(fill='x')
form_header.pack_propagate(False)

tk.Label(form_header, text="✉️", font=("Segoe UI Emoji", 24), 
         bg="#F0F8FF", fg=PRIMARY_COLOR).pack(pady=8)
tk.Label(form_header, text="Quick Message", 
         font=("Helvetica", 16, "bold"), 
         bg="#F0F8FF", fg=PRIMARY_COLOR).pack()

# Form Content
form_content = tk.Frame(form_frame, bg="white")
form_content.pack(fill='both', expand=True, padx=25, pady=20)

# Form fields
form_fields = [
    ("Full Name", "Enter your full name"),
    ("Email Address", "your.email@domain.com"),
    ("Phone Number", "+91 XXXXX XXXXX"),
    ("Company/Organization", "Optional")
]

form_entries = {}
for label_text, placeholder in form_fields:
    field_frame = tk.Frame(form_content, bg="white")
    field_frame.pack(fill='x', pady=8)
    
    tk.Label(field_frame, text=label_text, font=("Helvetica", 10, "bold"), 
             bg="white", fg="#2C3E50", anchor='w').pack(fill='x')
    
    entry = tk.Entry(field_frame, font=("Helvetica", 11), relief='solid', bd=1,
                    highlightbackground="#BDC3C7", highlightthickness=1,
                    bg="#F8F9FA", fg="#2C3E50")
    entry.pack(fill='x', pady=(3, 0), ipady=4)
    
    # Placeholder functionality
    entry.insert(0, placeholder)
    entry.config(fg="#95A5A6")
    
    def on_focus_in(event, e=entry, p=placeholder):
        if e.get() == p:
            e.delete(0, tk.END)
            e.config(fg="#2C3E50")
    
    def on_focus_out(event, e=entry, p=placeholder):
        if not e.get():
            e.insert(0, p)
            e.config(fg="#95A5A6")
    
    entry.bind('<FocusIn>', on_focus_in)
    entry.bind('<FocusOut>', on_focus_out)
    form_entries[label_text] = entry

# Message field
tk.Label(form_content, text="Message", font=("Helvetica", 10, "bold"), 
         bg="white", fg="#2C3E50", anchor='w').pack(fill='x', pady=(15, 0))

message_text = tk.Text(form_content, height=4, font=("Helvetica", 11), 
                      relief='solid', bd=1, highlightbackground="#BDC3C7",
                      highlightthickness=1, bg="#F8F9FA", fg="#2C3E50", wrap='word')
message_text.pack(fill='x', pady=(3, 15), padx=1)

# Placeholder for text widget
placeholder_msg = "Tell us about your project requirements, questions, or how we can help you..."
message_text.insert('1.0', placeholder_msg)
message_text.config(fg="#95A5A6")

def on_text_focus_in(event):
    if message_text.get('1.0', 'end-1c') == placeholder_msg:
        message_text.delete('1.0', tk.END)
        message_text.config(fg="#2C3E50")

def on_text_focus_out(event):
    if not message_text.get('1.0', 'end-1c').strip():
        message_text.insert('1.0', placeholder_msg)
        message_text.config(fg="#95A5A6")

message_text.bind('<FocusIn>', on_text_focus_in)
message_text.bind('<FocusOut>', on_text_focus_out)

# Send Message Button
def send_message():
    # Collect form data
    data = {}
    for label, entry in form_entries.items():
        value = entry.get().strip()
        if value and value != form_fields[[i[0] for i in form_fields].index(label)][1]:
            data[label] = value
    
    msg = message_text.get('1.0', 'end-1c').strip()
    if msg and msg != placeholder_msg:
        data['Message'] = msg
    
    if len(data) >= 3:  # At least name, email, and message
        messagebox.showinfo("Message Sent", 
                           "✅ Thank you for your message!\n\nOur team will respond within 24 hours.\n\nFor urgent matters, please call our support hotline.")
        
        # Clear form
        for entry in form_entries.values():
            entry.delete(0, tk.END)
            entry.insert(0, entry.master.winfo_children()[1].cget('text'))  # Reset placeholder
            entry.config(fg="#95A5A6")
        message_text.delete('1.0', tk.END)
        message_text.insert('1.0', placeholder_msg)
        message_text.config(fg="#95A5A6")
    else:
        messagebox.showwarning("Incomplete Form", "Please fill in at least your name, email, and message.")

send_btn = tk.Button(form_content, text="Send Message", command=send_message,
                    font=("Helvetica", 12, "bold"), bg=PRIMARY_COLOR, fg="white",
                    relief='flat', cursor='hand2', pady=10,
                    activebackground=HOVER_COLOR, activeforeground="white")
send_btn.pack(fill='x', pady=(5, 0))

# Hover effect for send button
def on_send_enter(e):
    send_btn.config(bg=HOVER_COLOR)
def on_send_leave(e):
    send_btn.config(bg=PRIMARY_COLOR)

send_btn.bind("<Enter>", on_send_enter)
send_btn.bind("<Leave>", on_send_leave)

# COLUMN 3: Business Hours & Location
hours_frame = tk.Frame(columns_frame, bg="white", relief='solid', bd=1,
                      highlightbackground="#E8F4FD", highlightthickness=2)
hours_frame.grid(row=0, column=2, sticky='nsew', padx=(15, 0), pady=10)

# Hours Header
hours_header = tk.Frame(hours_frame, bg="#F0F8FF", height=60)
hours_header.pack(fill='x')
hours_header.pack_propagate(False)

tk.Label(hours_header, text="🕒", font=("Segoe UI Emoji", 24), 
         bg="#F0F8FF", fg=PRIMARY_COLOR).pack(pady=8)
tk.Label(hours_header, text="Business Hours", 
         font=("Helvetica", 16, "bold"), 
         bg="#F0F8FF", fg=PRIMARY_COLOR).pack()

# Hours Content
hours_content = tk.Frame(hours_frame, bg="white")
hours_content.pack(fill='both', expand=True, padx=25, pady=20)

# Support Schedule
schedule_items = [
    ("Monday - Friday", "9:00 AM - 6:00 PM IST", "Full Support"),
    ("Saturday", "10:00 AM - 4:00 PM IST", "Limited Support"),
    ("Sunday", "Emergency Only", "Critical Issues"),
    ("Holidays", "On-Call Support", "Priority Cases")
]

for day, time, note in schedule_items:
    schedule_frame = tk.Frame(hours_content, bg="white")
    schedule_frame.pack(fill='x', pady=8)
    
    tk.Label(schedule_frame, text=day, font=("Helvetica", 11, "bold"), 
             bg="white", fg=PRIMARY_COLOR, anchor='w').pack(fill='x')
    tk.Label(schedule_frame, text=time, font=("Helvetica", 10), 
             bg="white", fg="#2C3E50", anchor='w').pack(fill='x')
    tk.Label(schedule_frame, text=note, font=("Helvetica", 9, "italic"), 
             bg="white", fg="#7F8C8D", anchor='w').pack(fill='x', pady=(0, 5))

# Separator
separator_frame = tk.Frame(hours_content, height=2, bg="#E8F4FD")
separator_frame.pack(fill='x', pady=15)

# Emergency Contact
emergency_frame = tk.Frame(hours_content, bg="#FFF5F5", relief='solid', bd=1,
                          highlightbackground="#FFB3BA", highlightthickness=1)
emergency_frame.pack(fill='x', pady=(10, 0))

tk.Label(emergency_frame, text="🚨 Emergency Support", 
         font=("Helvetica", 12, "bold"), 
         bg="#FFF5F5", fg="#C0392B").pack(pady=(8, 2))
tk.Label(emergency_frame, text="24/7 Critical Issues", 
         font=("Helvetica", 10), 
         bg="#FFF5F5", fg="#E74C3C").pack()
tk.Label(emergency_frame, text="+91-80-911-HELP", 
         font=("Helvetica", 11, "bold"), 
         bg="#FFF5F5", fg="#C0392B").pack(pady=(0, 8))

# Social Media Links
social_frame = tk.Frame(hours_content, bg="white")
social_frame.pack(fill='x', pady=(20, 0))

tk.Label(social_frame, text="Connect With Us", 
         font=("Helvetica", 12, "bold"), 
         bg="white", fg=PRIMARY_COLOR).pack(pady=(0, 10))

social_links = [
    ("🌐", "LinkedIn", "/company/rainpredictor"),
    ("📱", "Twitter", "@RainPredictorAI"),
    ("📧", "Newsletter", "Subscribe for updates")
]

for icon, platform, handle in social_links:
    social_item = tk.Frame(social_frame, bg="white")
    social_item.pack(fill='x', pady=2)
    
    tk.Label(social_item, text=icon, font=("Segoe UI Emoji", 12), 
             bg="white", fg=PRIMARY_COLOR).pack(side='left', padx=(0, 8))
    tk.Label(social_item, text=f"{platform}: {handle}", 
             font=("Helvetica", 10), bg="white", fg="#2C3E50").pack(side='left')

# Bottom Contact Banner
bottom_banner = tk.Frame(contact_content, bg="#34495E", height=80)
bottom_banner.pack(fill='x')
bottom_banner.pack_propagate(False)

banner_content = tk.Frame(bottom_banner, bg="#34495E")
banner_content.pack(expand=True, pady=15)

tk.Label(banner_content, text="🎯 Ready to Transform Your Weather Predictions?", 
         font=("Helvetica", 16, "bold"), 
         bg="#34495E", fg="white").pack()

contact_cta = tk.Label(banner_content, 
         text="Let's discuss how our AI-powered rain prediction can benefit your organization", 
         font=("Helvetica", 12), 
         bg="#34495E", fg="#BDC3C7")
contact_cta.pack(pady=(5, 0))

# ENHANCED PREDICTION PAGE - COMPACT VERSION WITH CENTERED LAYOUT
prediction_content = tk.Frame(pages["Prediction"], bg=SECONDARY_COLOR)
prediction_content.pack(fill='both', expand=True, padx=15, pady=10)

# Compact header
header_frame = tk.Frame(prediction_content, bg=SECONDARY_COLOR, height=50)
header_frame.pack(fill='x', pady=(0, 15))
header_frame.pack_propagate(False)

# Compact title
title_label = tk.Label(header_frame, text="Rain Prediction Analysis",
                      font=("Helvetica", 22, "bold"), bg=SECONDARY_COLOR, fg=PRIMARY_COLOR)
title_label.pack(pady=10)

# Main content frame with compact layout
main_prediction_frame = tk.Frame(prediction_content, bg=SECONDARY_COLOR)
main_prediction_frame.pack(fill='both', expand=True, padx=15)

# Configure grid layout with compact proportions
main_prediction_frame.grid_columnconfigure(0, weight=1)
main_prediction_frame.grid_rowconfigure(0, weight=0, minsize=80)   # Upload section
main_prediction_frame.grid_rowconfigure(1, weight=1, minsize=220)  # Preview section
main_prediction_frame.grid_rowconfigure(2, weight=2, minsize=140)  # Controls section

# Compact Upload Section
upload_frame = tk.Frame(main_prediction_frame, bg='white', relief='solid', bd=1, 
                       highlightbackground=PRIMARY_COLOR, highlightthickness=1)
upload_frame.grid(row=0, column=0, sticky='nsew', pady=(0, 10), ipady=5)

# Compact upload header
upload_header = tk.Frame(upload_frame, bg='white')
upload_header.pack(fill='x', pady=(8, 3))

tk.Label(upload_header, text="📁 Data Upload", font=("Helvetica", 14, "bold"), 
         bg='white', fg=PRIMARY_COLOR).pack()

# Compact upload button
upload_btn = tk.Button(upload_frame, text="📤 Choose CSV File", command=lambda: upload_file(), 
                      font=("Helvetica", 11, "bold"), bg=PRIMARY_COLOR, fg='white',
                      activebackground=HOVER_COLOR, activeforeground='white',
                      cursor="hand2", padx=20, pady=8, relief='flat',
                      bd=0, highlightthickness=0)
upload_btn.pack(pady=(3, 10))

# Add hover effects
def on_enter(e):
    upload_btn.config(bg=HOVER_COLOR)

def on_leave(e):
    upload_btn.config(bg=PRIMARY_COLOR)

upload_btn.bind("<Enter>", on_enter)
upload_btn.bind("<Leave>", on_leave)

# Compact Preview Section
preview_frame = tk.Frame(main_prediction_frame, bg='white', relief='solid', bd=1,
                        highlightbackground=PRIMARY_COLOR, highlightthickness=1)
preview_frame.grid(row=1, column=0, sticky='nsew', pady=(0, 10))

# Compact Controls Section
controls_frame = tk.Frame(main_prediction_frame, bg='white', relief='solid', bd=1,
                         highlightbackground=PRIMARY_COLOR, highlightthickness=1)
controls_frame.grid(row=2, column=0, sticky='nsew')

# Compact controls content frame
controls_content = tk.Frame(controls_frame, bg='white')
controls_content.pack(fill='both', expand=True, padx=15, pady=10)

def upload_file():
    global uploaded_df
    path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
    if path:
        try:
            uploaded_df = pd.read_csv(path)
            
            # Clear preview frame
            for widget in preview_frame.winfo_children():
                widget.destroy()
            
            # Compact preview header
            preview_header = tk.Frame(preview_frame, bg='white')
            preview_header.pack(fill='x', pady=(8, 5))
            
            tk.Label(preview_header, text="📋 Data Preview", font=("Helvetica", 14, "bold"), 
                    bg='white', fg=PRIMARY_COLOR).pack()
            
            # Compact data info
            info_frame = tk.Frame(preview_frame, bg='white')
            info_frame.pack(fill='x', padx=15, pady=(0, 5))
            
            tk.Label(info_frame, text=f"Shape: {uploaded_df.shape[0]} rows × {uploaded_df.shape[1]} columns", 
                    font=("Helvetica", 9), bg='white', fg='#666666').pack(side='left')
            
            # Compact treeview with scrollbar
            tree_frame = tk.Frame(preview_frame, bg='white')
            tree_frame.pack(fill='both', expand=True, padx=15, pady=(0, 10))
            
            # Scrollbars
            tree_scroll_y = ttk.Scrollbar(tree_frame, orient='vertical')
            tree_scroll_y.pack(side='right', fill='y')
            
            tree_scroll_x = ttk.Scrollbar(tree_frame, orient='horizontal')
            tree_scroll_x.pack(side='bottom', fill='x')
            
            tree = ttk.Treeview(tree_frame, 
                               yscrollcommand=tree_scroll_y.set,
                               xscrollcommand=tree_scroll_x.set,
                               height=6, style="Compact.Treeview")
            tree.pack(side='left', fill='both', expand=True)
            
            tree_scroll_y.config(command=tree.yview)
            tree_scroll_x.config(command=tree.xview)
            
            # Compact style for Treeview
            style = ttk.Style()
            style.configure("Compact.Treeview", 
                           font=("Helvetica", 9), 
                           rowheight=22,
                           fieldbackground='white',
                           background='white')
            style.configure("Compact.Treeview.Heading", 
                           font=("Helvetica", 10, "bold"), 
                           foreground=PRIMARY_COLOR,
                           background='#f0f0f0')
            style.map("Compact.Treeview", 
                     background=[('selected', PRIMARY_COLOR)],
                     foreground=[('selected', 'white')])
            
            tree["columns"] = list(uploaded_df.columns)
            tree["show"] = "headings"
            
            for col in uploaded_df.columns:
                tree.heading(col, text=col, anchor='center')
                tree.column(col, width=100, anchor='center', minwidth=70)
            
            for _, row in uploaded_df.head(10).iterrows():
                tree.insert("", "end", values=list(row))

            show_buttons()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load CSV file: {str(e)}")

def show_buttons():
    # Clear existing content
    for widget in controls_content.winfo_children():
        widget.destroy()
    
    # Compact controls header
    controls_header = tk.Frame(controls_content, bg='white')
    controls_header.pack(fill='x', pady=(0, 12))
    
    tk.Label(controls_header, text="⚙️ Model Configuration", font=("Helvetica", 14, "bold"), 
            bg='white', fg=PRIMARY_COLOR).pack()

    # CENTERED configuration row - all dropdowns in same row
    config_row = tk.Frame(controls_content, bg='white')
    config_row.pack(pady=(0, 12))

    # Target column selection
    target_frame = tk.Frame(config_row, bg='white')
    target_frame.pack(side='left', padx=15)
    
    tk.Label(target_frame, text="🎯 Target Column:", 
            font=("Helvetica", 10, "bold"), bg='white', fg=TEXT_COLOR).pack(anchor='w')
    
    target_dropdown = ttk.Combobox(target_frame, textvariable=target_column_var, 
                                  values=list(uploaded_df.columns), width=15, 
                                  font=("Helvetica", 11), state='readonly')
    target_dropdown.pack(pady=(2, 0))
    target_dropdown.set(uploaded_df.columns[-1])

    # Algorithm selection
    algorithm_frame = tk.Frame(config_row, bg='white')
    algorithm_frame.pack(side='left', padx=15)
    
    tk.Label(algorithm_frame, text="🤖 Algorithm:", font=("Helvetica", 10, "bold"), 
            bg='white', fg=TEXT_COLOR).pack(anchor='w')
    
    algorithm_dropdown = ttk.Combobox(algorithm_frame, textvariable=algorithm_var, 
                                     values=["Logistic Regression", "Random Forest", "SVM", 
                                            "KNN", "Decision Tree", "Naive Bayes"],
                                     width=15, font=("Helvetica", 11), state='readonly')
    algorithm_dropdown.pack(pady=(2, 0))
    algorithm_dropdown.set("Logistic Regression")

    # Graph type selection
    graph_frame = tk.Frame(config_row, bg='white')
    graph_frame.pack(side='left', padx=15)
    
    tk.Label(graph_frame, text="📊 Graph Type:", font=("Helvetica", 10, "bold"), 
            bg='white', fg=TEXT_COLOR).pack(anchor='w')
    
    graph_dropdown = ttk.Combobox(graph_frame, textvariable=graph_type_var, 
                                 values=["Correlation Heatmap", "Distribution Plot", 
                                        "Box Plot", "Scatter Plot", "Feature Importance"],
                                 width=15, font=("Helvetica", 11), state='readonly')
    graph_dropdown.pack(pady=(2, 0))
    graph_dropdown.set("Correlation Heatmap")

    # CENTERED action buttons - all buttons in same row
    buttons_container = tk.Frame(controls_content, bg='white')
    buttons_container.pack(pady=(5, 0))

    # Compact button style
    button_style = {
        'font': ("Helvetica", 12, "bold"),
        'bg': PRIMARY_COLOR,
        'fg': 'white',
        'activebackground': HOVER_COLOR,
        'activeforeground': 'white',
        'cursor': "hand2",
        'padx': 20,
        'pady': 12,
        'relief': 'flat',
        'bd': 0,
        'highlightthickness': 0
    }

    # All buttons in one centered row
    btn1 = tk.Button(buttons_container, text="🔧 Preprocess", command=do_preprocessing, **button_style)
    btn1.pack(side='left', padx=8)

    btn2 = tk.Button(buttons_container, text="🎯 Train Model", command=train_and_score, **button_style)
    btn2.pack(side='left', padx=8)

    btn3 = tk.Button(buttons_container, text="📈 Visualize", command=show_graph, **button_style)
    btn3.pack(side='left', padx=8)

    btn4 = tk.Button(buttons_container, text="📊 View Results", command=result_analysis, **button_style)
    btn4.pack(side='left', padx=8)

    btn5 = tk.Button(buttons_container, text="🔮 Predict New", command=unseen_input_form, **button_style)
    btn5.pack(side='left', padx=8)

    # Compact hover effects for all buttons
    buttons = [btn1, btn2, btn3, btn4, btn5]
    
    for btn in buttons:
        def make_hover_effect(button):
            def on_enter(e):
                button.config(bg=HOVER_COLOR)
            def on_leave(e):
                button.config(bg=PRIMARY_COLOR)
            return on_enter, on_leave
        
        enter_func, leave_func = make_hover_effect(btn)
        btn.bind("<Enter>", enter_func)
        btn.bind("<Leave>", leave_func)


def do_preprocessing():
    if uploaded_df is None:
        messagebox.showerror("Error", "Upload data first")
        return
    selected_col = target_column_var.get()
    if selected_col not in uploaded_df.columns:
        messagebox.showerror("Error", "Select a valid target column")
        return
    preprocess_data(uploaded_df, selected_col)
    messagebox.showinfo("Success", "✅ Data Preprocessed Successfully!")

def train_and_score():
    try:
        selected_algorithm = algorithm_var.get()
        score = train_model(selected_algorithm)
        messagebox.showinfo("Training Complete", f"🎯 Model trained with {selected_algorithm}\n📊 Accuracy: {round(score * 100, 2)}%")
    except Exception as e:
        messagebox.showerror("Training Error", str(e))

def show_graph():
    if uploaded_df is not None:
        selected_graph = graph_type_var.get()
        target_col = target_column_var.get()
        if selected_graph == "Correlation Heatmap":
            plot_correlation(uploaded_df)
        else:
            plot_graphs(uploaded_df, selected_graph, target_col)
    else:
        messagebox.showerror("Error", "Please upload data first")

def result_analysis():
    try:
        show_classification_report()
    except Exception as e:
        messagebox.showerror("Error", str(e))
def unseen_input_form():
    if uploaded_df is None:
        messagebox.showerror("Error", "Please upload data first")
        return
    
    # Create new window for unseen data input
    input_window = tk.Toplevel(app)
    input_window.title("Predict New Data")
    input_window.geometry("650x750")
    input_window.config(bg=SECONDARY_COLOR)
    input_window.resizable(False, False)
    
    # Center the window
    input_window.transient(app)
    input_window.grab_set()
    
    # Header with improved styling
    header_frame = tk.Frame(input_window, bg=PRIMARY_COLOR, height=80)
    header_frame.pack(fill='x')
    header_frame.pack_propagate(False)
    
    tk.Label(header_frame, text="New Data Prediction", font=("Helvetica", 22, "bold"), 
            bg=PRIMARY_COLOR, fg=SECONDARY_COLOR).pack(pady=25)
    
    # Main content container
    main_frame = tk.Frame(input_window, bg=SECONDARY_COLOR)
    main_frame.pack(fill='both', expand=True, padx=40, pady=30)
    
    # Professional instructions panel
    instruction_frame = tk.Frame(main_frame, bg='#f8f9fa', relief='solid', bd=1, highlightbackground='#dee2e6')
    instruction_frame.pack(fill='x', pady=(0, 25))
    
    tk.Label(instruction_frame, text="Input Guidelines", font=("Helvetica", 16, "bold"), 
            bg='#f8f9fa', fg='#495057').pack(pady=15)
    
    instructions = [
        "• Enter numerical values for continuous features (e.g., 25.5, 180.2)",
        "• Select appropriate values from dropdown menus for categorical features",
        "• Use binary values (0 or 1) for yes/no type features",
        "• Ensure all fields are completed before prediction",
        "• Values should be within reasonable ranges for accurate predictions"
    ]
    
    for instruction in instructions:
        tk.Label(instruction_frame, text=instruction, font=("Helvetica", 10), 
                bg='#f8f9fa', fg='#6c757d', anchor='w', justify='left').pack(padx=20, pady=2, fill='x')
    
    # Input fields container
    input_fields_frame = tk.Frame(main_frame, bg=SECONDARY_COLOR)
    input_fields_frame.pack(fill='both', expand=True)
    
    # Create scrollable frame for inputs
    canvas = tk.Canvas(input_fields_frame, bg=SECONDARY_COLOR, highlightthickness=0)
    scrollbar = ttk.Scrollbar(input_fields_frame, orient="vertical", command=canvas.yview)
    scrollable_frame = tk.Frame(canvas, bg=SECONDARY_COLOR)
    
    scrollable_frame.bind(
        "<Configure>",
        lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
    )
    
    canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)
    
    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")
    
    global unseen_inputs
    unseen_inputs = {}
    
    features = [col for col in uploaded_df.columns if col != target_column_var.get()]
    
    # Section header
    tk.Label(scrollable_frame, text="Feature Values", font=("Helvetica", 16, "bold"), 
            bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack(pady=(20, 25))
    
    # Create professional input fields
    for i, col in enumerate(features):
        row_frame = tk.Frame(scrollable_frame, bg=SECONDARY_COLOR)
        row_frame.pack(fill='x', pady=10, padx=20)
        
        # Feature label with improved styling
        label = tk.Label(row_frame, text=f"{col.replace('_', ' ').title()}:", 
                        width=28, anchor='w', font=("Helvetica", 11, "bold"), 
                        bg=SECONDARY_COLOR, fg='#2c3e50')
        label.pack(side='left', padx=(0, 15))
        
        # Check if column is categorical
        if col in label_encoders:
            # Professional Combobox for categorical columns
            valid_values = list(label_encoders[col].classes_)
            var = tk.StringVar()
            entry = ttk.Combobox(row_frame, textvariable=var, values=valid_values, 
                               width=25, font=("Helvetica", 11), state="readonly")
            entry.set("Select...")
            
            # Style the combobox
            style = ttk.Style()
            style.configure('TCombobox', fieldbackground='white', 
                          borderwidth=1, relief='solid')
        else:
            # Professional Entry for numerical columns
            entry = tk.Entry(row_frame, font=("Helvetica", 11), width=27, 
                           relief='solid', bd=1, highlightbackground='#ced4da',
                           highlightthickness=1, bg='white', fg='#495057')
            
            # Add subtle placeholder behavior
            entry.bind('<FocusIn>', lambda e, entry=entry: entry.configure(bg='#f8f9fa'))
            entry.bind('<FocusOut>', lambda e, entry=entry: entry.configure(bg='white'))
        
        entry.pack(side='left')
        unseen_inputs[col] = entry
    
    # Professional button frame - centered
    button_frame = tk.Frame(input_window, bg=SECONDARY_COLOR)
    button_frame.pack(fill='x', pady=(20, 30))
    
    # Create centered button container
    button_container = tk.Frame(button_frame, bg=SECONDARY_COLOR)
    button_container.pack(expand=True)
    
    # Professional styled buttons
    def create_styled_button(parent, text, command, bg_color, fg_color='white', width=12):
        btn = tk.Button(parent, text=text, command=command, 
                       font=("Helvetica", 11, "bold"), width=width,
                       bg=bg_color, fg=fg_color, relief='flat', 
                       cursor='hand2', pady=8)
        
        # Add hover effects
        def on_enter(e):
            btn.configure(bg=bg_color, relief='raised')
        def on_leave(e):
            btn.configure(bg=bg_color, relief='flat')
        
        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        
        return btn
    
    # Predict button
    predict_btn = create_styled_button(button_container, "Predict", 
                                     lambda: predict_and_close(), 
                                     '#28a745', 'white', 14)
    predict_btn.pack(side='left', padx=10)
    
    # Clear button
    clear_btn = create_styled_button(button_container, "Clear All", 
                                   lambda: clear_all_inputs(), 
                                   '#6c757d', 'white', 12)
    clear_btn.pack(side='left', padx=10)
    
    # Cancel button
    cancel_btn = create_styled_button(button_container, "Cancel", 
                                    input_window.destroy, 
                                    '#dc3545', 'white', 12)
    cancel_btn.pack(side='left', padx=10)
    
    # Helper function to clear all inputs
    def clear_all_inputs():
        for col, entry in unseen_inputs.items():
            if col in label_encoders:
                entry.set("Select...")
            else:
                entry.delete(0, 'end')
    
    # Prediction function with validation
    def predict_and_close():
        try:
            # Validate and collect input data
            data = {}
            for col, entry in unseen_inputs.items():
                if col in label_encoders:
                    value = entry.get().strip()
                    if not value or value == "Select...":
                        messagebox.showerror("Input Error", f"Please select a value for {col}")
                        return
                    # For categorical columns, ensure value is in valid categories
                    valid_values = list(label_encoders[col].classes_)
                    if value not in valid_values:
                        messagebox.showerror("Input Error", f"Invalid value for {col}. Choose from: {', '.join(valid_values)}")
                        return
                    data[col] = [value]
                else:
                    value = entry.get().strip()
                    if not value:
                        messagebox.showerror("Input Error", f"Please enter a value for {col}")
                        return
                    # For numerical columns, validate as float
                    try:
                        data[col] = [float(value)]
                    except ValueError:
                        messagebox.showerror("Input Error", f"Please enter a valid numerical value for {col}")
                        return
            
            unseen_df = pd.DataFrame(data)
            result = predict_unseen(unseen_df)
            
            # Show result in a nice format
            result_text = result[0]
            messagebox.showinfo("Prediction Result", f"Predicted Result: {result_text}")
            
            # Close the window after successful prediction
            input_window.destroy()
            
        except Exception as e:
            messagebox.showerror("Prediction Error", f"An error occurred: {str(e)}")
    
    # Add subtle separator line above buttons
    separator = tk.Frame(input_window, height=1, bg='#dee2e6')
    separator.pack(fill='x', pady=(0, 20))
    
    # Enable mouse wheel scrolling
    def on_mousewheel(event):
        canvas.yview_scroll(int(-1*(event.delta/120)), "units")
    
    canvas.bind("<MouseWheel>", on_mousewheel)
    
    # Set focus to first input field
    if unseen_inputs:
        first_entry = list(unseen_inputs.values())[0]
        first_entry.focus_set()

# Set initial page and highlight
show_page("Home")
nav_buttons[0].config(bg=SECONDARY_COLOR, fg=PRIMARY_COLOR, relief='sunken')

app.mainloop()
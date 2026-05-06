"""
recommender.py
--------------
Core recommendation engine for T14.3 Weekend Trip Recommender.

Pipeline:
1. Build / load a destination catalogue (GeoNames + curated metadata + Wikipedia tourist lists).
2. Embed every destination's description with sentence-transformers (all-MiniLM-L6-v2).
3. At query time, embed the user query and return cosine-similarity ranked results with
   an LLM-generated "why this place" justification via the free Gemini API.

If the Gemini API key is not set, a rule-based fallback justification is used.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import time
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import google.generativeai as genai

# Lazy imports so Streamlit can show spinner messages
_model = None
_embeddings = None
_catalogue = None

CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)
CATALOGUE_PATH = CACHE_DIR / "catalogue.json"
EMBEDDINGS_PATH = CACHE_DIR / "embeddings.npy"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")  # set in HF Space secrets or .env

# --- GeoNames Administrative Codes for India ---
STATE_MAPPING = {
    "01": "Andaman and Nicobar", "02": "Andhra Pradesh", "30": "Arunachal Pradesh",
    "03": "Assam", "34": "Bihar", "05": "Chandigarh", "37": "Chhattisgarh",
    "07": "Delhi", "33": "Goa", "09": "Gujarat", "10": "Haryana",
    "11": "Himachal Pradesh", "12": "Jammu and Kashmir", "38": "Jharkhand",
    "19": "Karnataka", "13": "Kerala", "14": "Lakshadweep", "35": "Madhya Pradesh",
    "16": "Maharashtra", "17": "Manipur", "18": "Meghalaya", "31": "Mizoram",
    "20": "Nagaland", "21": "Odisha", "22": "Puducherry", "23": "Punjab",
    "24": "Rajasthan", "29": "Sikkim", "25": "Tamil Nadu", "40": "Telangana",
    "26": "Tripura", "36": "Uttar Pradesh", "39": "Uttarakhand", "28": "West Bengal",
    "41": "Ladakh", "52": "Dadra and Nagar Haveli and Daman and Diu", "00": "India"
}


# ── Destination catalogue ─────────────────────────────────────────────────────

CURATED_DESTINATIONS = [
    # --- Hill stations ---
    {"name": "Manali", "state": "Himachal Pradesh", "climate": "Cold alpine", "budget": "Mid-range",
     "best_season": "Summer", "tags": ["snow", "trekking", "Rohtang Pass", "adventure"],
     "types": ["Hill station", "Adventure"],
     "description": "Manali is a high-altitude Himalayan resort town in Himachal Pradesh, popular for snow-capped mountains, river Beas, Rohtang Pass, Solang Valley skiing, and Hadimba temple. Perfect for trekking, camping, river rafting and paragliding. Lush pine forests and apple orchards surround the town."},
    {"name": "Shimla", "state": "Himachal Pradesh", "climate": "Cool temperate", "budget": "Mid-range",
     "best_season": "Summer", "tags": ["colonial", "toy train", "Mall Road", "apple orchards"],
     "types": ["Hill station", "Heritage"],
     "description": "Shimla is the capital of Himachal Pradesh, a charming colonial hill station with Victorian architecture, the famous Mall Road, Jakhu temple, Kufri skiing and scenic toy train rides through UNESCO-listed Kalka-Shimla railway. Ideal for families and heritage lovers."},
    {"name": "Munnar", "state": "Kerala", "climate": "Cool and misty", "budget": "Mid-range",
     "best_season": "Winter", "tags": ["tea gardens", "waterfalls", "misty", "wildlife"],
     "types": ["Hill station", "Nature"],
     "description": "Munnar is a breathtaking hill station in Kerala with vast rolling tea plantations, mist-covered mountains, Eravikulam National Park with Nilgiri tahr, Attukal and Lakkam waterfalls. Ideal for nature lovers, honeymooners, and those seeking peaceful misty retreats with fresh mountain air."},
    {"name": "Ooty", "state": "Tamil Nadu", "climate": "Cool and pleasant", "budget": "Budget",
     "best_season": "Summer", "tags": ["toy train", "rose garden", "botanical garden", "Nilgiris"],
     "types": ["Hill station", "Nature"],
     "description": "Ooty (Udhagamandalam) in the Nilgiri Hills is Tamil Nadu's premier hill station with the famous Nilgiri Mountain Railway toy train, lush botanical gardens, rose gardens, Doddabetta peak, and Ooty lake. Perfect for family trips and nature walks amidst eucalyptus and pine forests."},
    {"name": "Coorg", "state": "Karnataka", "climate": "Tropical highland", "budget": "Mid-range",
     "best_season": "Winter", "tags": ["coffee plantations", "waterfalls", "rainforest", "spices"],
     "types": ["Hill station", "Nature", "Wellness"],
     "description": "Coorg (Kodagu) is India's coffee capital, a lush highland in Karnataka covered with coffee and spice plantations, dense rainforests, the Abbey and Irupu waterfalls, and Nagarhole national park nearby. It offers homestays, plantation walks, river rafting and is perfect for a rejuvenating retreat."},
    {"name": "Darjeeling", "state": "West Bengal", "climate": "Cold and foggy", "budget": "Budget",
     "best_season": "Summer", "tags": ["tea", "toy train", "Himalayan views", "Tiger Hill"],
     "types": ["Hill station", "Heritage"],
     "description": "Darjeeling is world-famous for its Darjeeling tea, the UNESCO Darjeeling Himalayan Railway toy train, stunning sunrise views of Kangchenjunga from Tiger Hill, Buddhist monasteries, and colonial-era charm. A perfect misty mountain escape with trekking to Sandakphu."},
    {"name": "Mussoorie", "state": "Uttarakhand", "climate": "Cool temperate", "budget": "Budget",
     "best_season": "Summer", "tags": ["Kempty Falls", "Mall Road", "Himalayan views", "romantic"],
     "types": ["Hill station"],
     "description": "Mussoorie, the 'Queen of Hills', is a popular hill station in Uttarakhand with panoramic Himalayan views, the scenic Mall Road, Kempty Falls, Gun Hill, Camel's Back Road, and Lal Tibba. Ideal for couples and families seeking a quick Himalayan retreat from Delhi."},
    {"name": "Kodaikanal", "state": "Tamil Nadu", "climate": "Cool and pleasant", "budget": "Budget",
     "best_season": "Summer", "tags": ["lake", "cycling", "waterfalls", "forests"],
     "types": ["Hill station", "Nature"],
     "description": "Kodaikanal, the 'Princess of Hill Stations', is a serene Tamil Nadu retreat with a beautiful star-shaped lake, Pillar Rocks, Coaker's Walk with misty valley views, Silver Cascade waterfall, and dense shola forests. Perfect for cycling, boating, and peaceful nature walks."},
    {"name": "Kasol", "state": "Himachal Pradesh", "climate": "Cold alpine", "budget": "Budget",
     "best_season": "Summer", "tags": ["backpacking", "trekking", "Parvati Valley", "camping"],
     "types": ["Adventure", "Hill station"],
     "description": "Kasol is a small hamlet in Parvati Valley, Himachal Pradesh, a backpacker's haven known for its laid-back vibe, treks to Kheerganga hot springs, Malana village, and Pin Parvati Pass. Surrounded by dense pine forests along the Parvati river, ideal for camping and trekking."},
    {"name": "Nainital", "state": "Uttarakhand", "climate": "Cool temperate", "budget": "Budget",
     "best_season": "Summer", "tags": ["lake", "boating", "cable car", "Kumaon hills"],
     "types": ["Hill station", "Nature"],
     "description": "Nainital is a charming Kumaon hill station in Uttarakhand built around the pear-shaped Naini Lake, with boating, the Naina Devi temple, Snow View Point cable car, and Mall Road shopping. Jim Corbett National Park is nearby. Perfect for families and couples."},

    # --- Beaches ---
    {"name": "Goa", "state": "Goa", "climate": "Tropical", "budget": "Mid-range",
     "best_season": "Winter", "tags": ["beaches", "nightlife", "seafood", "Portuguese heritage", "party"],
     "types": ["Beach", "Heritage", "Party"],
     "description": "Goa is India's most famous beach destination with stunning beaches like Baga, Calangute, Anjuna, Palolem, and Arambol, vibrant nightlife, water sports, Portuguese architecture, spice plantations, and fresh seafood. Perfect for parties, relaxation, water sports, and heritage exploration."},
    {"name": "Andaman Islands", "state": "Andaman & Nicobar", "climate": "Tropical maritime", "budget": "Premium",
     "best_season": "Winter", "tags": ["coral reefs", "scuba diving", "pristine beaches", "Radhanagar"],
     "types": ["Beach", "Adventure", "Nature"],
     "description": "The Andaman Islands offer some of India's most pristine beaches like Radhanagar Beach (Asia's best), crystal-clear turquoise waters, world-class scuba diving and snorkelling at Elephant Beach, Cellular Jail heritage site, and mangrove forests. A tropical paradise for beach lovers and divers."},
    {"name": "Varkala", "state": "Kerala", "climate": "Tropical", "budget": "Budget",
     "best_season": "Winter", "tags": ["cliffside beach", "Ayurveda", "relaxing", "sunset"],
     "types": ["Beach", "Wellness"],
     "description": "Varkala is Kerala's stunning cliffside beach destination with red laterite cliffs dramatically rising above the Arabian Sea, the Papanasam beach with Ayurvedic spas, yoga retreats, Janardana Swami temple, and a laid-back hippie-chic vibe. Perfect for relaxation, Ayurveda treatments and sunsets."},
    {"name": "Pondicherry", "state": "Puducherry", "climate": "Tropical", "budget": "Budget",
     "best_season": "Winter", "tags": ["French quarter", "beaches", "Auroville", "yoga", "cafes"],
     "types": ["Beach", "Heritage", "Wellness"],
     "description": "Pondicherry is a unique union territory with a charming French quarter, colourful colonial architecture, Promenade Beach, Auroville spiritual township, Sri Aurobindo Ashram, and excellent cafes and bakeries. Perfect for a quiet spiritual retreat combined with beach relaxation and French-Indian culture."},
    {"name": "Kovalam", "state": "Kerala", "climate": "Tropical", "budget": "Mid-range",
     "best_season": "Winter", "tags": ["lighthouse beach", "Ayurveda", "surfing", "Kerala cuisine"],
     "types": ["Beach", "Wellness"],
     "description": "Kovalam near Thiruvananthapuram is Kerala's premier beach resort with three beautiful crescent beaches, a picturesque lighthouse, Ayurveda resorts, surfing, and fresh Kerala seafood. Ideal for beach relaxation combined with Ayurvedic wellness treatments."},
    {"name": "Diu", "state": "Dadu & Diu", "climate": "Semi-arid coastal", "budget": "Budget",
     "best_season": "Winter", "tags": ["quiet beach", "Portuguese fort", "alcohol-free stress", "peaceful"],
     "types": ["Beach", "Heritage"],
     "description": "Diu is an underrated gem on Gujarat's coast with pristine beaches like Nagoa Beach, imposing Portuguese fort, St. Paul's Church, Gangeshwar temple, and a relaxed vibe. Being a union territory it allows alcohol (rare in Gujarat), making it popular for peaceful getaways with water sports."},
    {"name": "Lakshadweep", "state": "Lakshadweep", "climate": "Tropical maritime", "budget": "Premium",
     "best_season": "Winter", "tags": ["coral atoll", "scuba diving", "snorkelling", "pristine", "remote"],
     "types": ["Beach", "Adventure", "Nature"],
     "description": "Lakshadweep is an archipelago of 36 coral islands in the Arabian Sea with the most pristine beaches, clear lagoons, rich coral reefs, scuba diving, and snorkelling in India. Agatti, Bangaram and Kadmat islands offer exclusive resort experiences. Entry requires a permit — an ultimate remote paradise."},

    # --- Heritage & Culture ---
    {"name": "Varanasi", "state": "Uttar Pradesh", "climate": "Continental", "budget": "Budget",
     "best_season": "Winter", "tags": ["Ganges ghats", "Ganga aarti", "temples", "spiritual", "oldest city"],
     "types": ["Heritage", "Spiritual"],
     "description": "Varanasi (Kashi) on the banks of the Ganges is one of the world's oldest living cities and the spiritual capital of India. Famous for the mesmerising Ganga Aarti at Dashashwamedh Ghat, 88 ghats, the Kashi Vishwanath temple, narrow ancient lanes, silk weaving, and philosophical traditions. A profound spiritual experience."},
    {"name": "Jaipur", "state": "Rajasthan", "climate": "Semi-arid", "budget": "Mid-range",
     "best_season": "Winter", "tags": ["Pink City", "Amer Fort", "palaces", "Hawa Mahal", "Rajput heritage"],
     "types": ["Heritage", "Culture"],
     "description": "Jaipur, the Pink City, is Rajasthan's capital with magnificent Amer Fort, City Palace, Hawa Mahal, Jantar Mantar observatory, Nahargarh Fort, vibrant bazaars with jewellery and textiles, and the famous Rajasthani cuisine. A key stop on the Golden Triangle and a treasure trove of Rajput architecture."},
    {"name": "Agra", "state": "Uttar Pradesh", "climate": "Continental", "budget": "Budget",
     "best_season": "Winter", "tags": ["Taj Mahal", "Mughal heritage", "Agra Fort", "UNESCO"],
     "types": ["Heritage"],
     "description": "Agra is home to the iconic Taj Mahal, one of the Seven Wonders of the World, built by Mughal emperor Shah Jahan. Also houses the magnificent Agra Fort, Itimad-ud-Daulah (Baby Taj), Mehtab Bagh, and the ghost city of Fatehpur Sikri nearby. Essential Mughal heritage destination."},
    {"name": "Hampi", "state": "Karnataka", "climate": "Semi-arid", "budget": "Budget",
     "best_season": "Winter", "tags": ["ruins", "Vijayanagara empire", "boulders", "UNESCO", "ancient temples"],
     "types": ["Heritage", "Adventure"],
     "description": "Hampi is a UNESCO World Heritage Site in Karnataka with spectacular ruins of the Vijayanagara empire scattered across a surreal boulder-strewn landscape. Features the Virupaksha temple, Vittala temple with stone chariot, Lotus Mahal, elephant stables, and the Tungabhadra river. A unique historical and geological wonder."},
    {"name": "Khajuraho", "state": "Madhya Pradesh", "climate": "Continental", "budget": "Budget",
     "best_season": "Winter", "tags": ["erotic temples", "UNESCO", "medieval", "Chandela", "sculpture"],
     "types": ["Heritage"],
     "description": "Khajuraho in Madhya Pradesh is a UNESCO World Heritage Site famous for its group of medieval Hindu and Jain temples adorned with exquisite erotic sculptures, representing the artistic peak of Chandela dynasty (950-1050 CE). The Western Group of temples is particularly stunning, especially during the evening light show."},
    {"name": "Mysuru", "state": "Karnataka", "climate": "Pleasant tropical", "budget": "Budget",
     "best_season": "Winter", "tags": ["Mysore Palace", "Dasara", "silk", "Chamundi Hills", "gardens"],
     "types": ["Heritage", "Culture"],
     "description": "Mysuru (Mysore) is Karnataka's cultural capital with the magnificent illuminated Mysore Palace, Chamundi Hills temple, Brindavan Gardens, Jaganmohan Palace art gallery, and the world-famous Mysore Dasara festival. Known for Mysore silk, sandal soap, and the Ashtanga yoga tradition. A regal and cultured city."},
    {"name": "Udaipur", "state": "Rajasthan", "climate": "Semi-arid", "budget": "Mid-range",
     "best_season": "Winter", "tags": ["Lake City", "Lake Pichola", "City Palace", "romantic", "Rajput"],
     "types": ["Heritage", "Romantic"],
     "description": "Udaipur, the City of Lakes, is Rajasthan's most romantic city with the majestic City Palace on Lake Pichola, the floating Lake Palace hotel, Jag Mandir, Saheliyon-ki-Bari garden, and the traditional Shilpgram craft village. Known for its Rajput grandeur, it's perfect for honeymooners and heritage lovers."},
    {"name": "Mahabalipuram", "state": "Tamil Nadu", "climate": "Tropical coastal", "budget": "Budget",
     "best_season": "Winter", "tags": ["shore temples", "UNESCO", "rock carvings", "Pallava", "beach"],
     "types": ["Heritage", "Beach"],
     "description": "Mahabalipuram (Mamallapuram) is a coastal UNESCO World Heritage town in Tamil Nadu with spectacular 7th-century Pallava monuments — Shore Temple, Pancha Rathas, Arjuna's Penance rock relief, and cave temples — right beside the Bay of Bengal. Perfect for history enthusiasts who also want a beach experience."},

    # --- Wildlife & Nature ---
    {"name": "Ranthambore", "state": "Rajasthan", "climate": "Semi-arid", "budget": "Premium",
     "best_season": "Winter", "tags": ["tiger safari", "national park", "wildlife photography", "fort ruins"],
     "types": ["Wildlife", "Adventure"],
     "description": "Ranthambore National Park in Rajasthan is one of India's best tiger reserves with excellent chances of tiger sightings in a dramatic landscape of dry deciduous forests, lakes, and 10th-century Ranthambore Fort ruins. Famous for photogenic tigers by the waterside. Best for wildlife safaris and photography."},
    {"name": "Jim Corbett", "state": "Uttarakhand", "climate": "Sub-Himalayan", "budget": "Premium",
     "best_season": "Winter", "tags": ["tigers", "elephants", "jungle safari", "Ramganga river"],
     "types": ["Wildlife", "Nature"],
     "description": "Jim Corbett National Park is India's oldest national park in the Himalayan foothills of Uttarakhand with diverse wildlife including Bengal tigers, Asian elephants, leopards, over 600 bird species, and the Ramganga river. Offers jeep and elephant safaris through sal forests. A classic Indian wildlife experience."},
    {"name": "Kaziranga", "state": "Assam", "climate": "Subtropical", "budget": "Mid-range",
     "best_season": "Winter", "tags": ["one-horned rhino", "UNESCO", "elephants", "tigers", "Brahmaputra"],
     "types": ["Wildlife", "Nature"],
     "description": "Kaziranga National Park in Assam is a UNESCO World Heritage Site with the world's largest population of one-horned rhinoceroses, along with tigers, wild water buffalo, swamp deer, and migratory birds on the Brahmaputra floodplain. Jeep and elephant safaris available. An extraordinary wildlife sanctuary."},
    {"name": "Sundarbans", "state": "West Bengal", "climate": "Tropical", "budget": "Budget",
     "best_season": "Winter", "tags": ["mangroves", "Royal Bengal tiger", "boat safari", "UNESCO"],
     "types": ["Wildlife", "Nature", "Adventure"],
     "description": "The Sundarbans is the world's largest mangrove forest and a UNESCO World Heritage Site shared between India and Bangladesh, home to the elusive Royal Bengal Tiger that swims between islands, saltwater crocodiles, Irrawaddy dolphins, and hundreds of bird species. Boat safaris through tidal waterways are unforgettable."},
    {"name": "Nagarhole", "state": "Karnataka", "climate": "Tropical highland", "budget": "Mid-range",
     "best_season": "Winter", "tags": ["elephants", "tigers", "leopards", "jungle lodge", "jeep safari"],
     "types": ["Wildlife", "Nature"],
     "description": "Nagarhole (Rajiv Gandhi) National Park in Karnataka is part of the Nilgiri Biosphere Reserve with dense deciduous forests harbouring tigers, leopards, Asian elephants, gaur, dholes, and 270+ bird species. Known for the Kabini reservoir with excellent elephant sightings. Luxury jungle lodges available."},
    {"name": "Valley of Flowers", "state": "Uttarakhand", "climate": "Alpine", "budget": "Budget",
     "best_season": "Monsoon", "tags": ["UNESCO", "wildflowers", "Himalayan trek", "alpine meadows"],
     "types": ["Nature", "Adventure"],
     "description": "Valley of Flowers is a UNESCO World Heritage alpine meadow in Uttarakhand's Zanskar range, accessible via a scenic trek from Govindghat to Ghangaria. Bursts into a riot of colour with hundreds of endemic Himalayan wildflowers in July-August, alongside rare fauna. Combined with Hemkund Sahib pilgrimage."},

    # --- Spiritual ---
    {"name": "Rishikesh", "state": "Uttarakhand", "climate": "Sub-Himalayan", "budget": "Budget",
     "best_season": "Winter", "tags": ["yoga", "river rafting", "Ganges", "ashrams", "adventure", "spiritual"],
     "types": ["Spiritual", "Adventure", "Wellness"],
     "description": "Rishikesh, the 'Yoga Capital of the World', sits at the Ganges' foothills in Uttarakhand. Famous for Ganga aarti at Triveni Ghat, white-water rafting, bungee jumping, Beatles Ashram, Laxman Jhula, and countless yoga and meditation centres. Attracts spiritual seekers and adventure sports enthusiasts alike."},
    {"name": "Tirupati", "state": "Andhra Pradesh", "climate": "Tropical", "budget": "Budget",
     "best_season": "All year", "tags": ["Balaji temple", "pilgrimage", "richest temple", "Tirumala"],
     "types": ["Spiritual"],
     "description": "Tirupati is home to the Tirumala Venkateswara Temple, the world's richest and most-visited religious site, receiving over 50,000 pilgrims daily. The hilltop temple dedicated to Lord Balaji in the Seshachalam hills is considered the most powerful Vaishnava shrine and attracts devotees from across India."},
    {"name": "Amritsar", "state": "Punjab", "climate": "Continental", "budget": "Budget",
     "best_season": "Winter", "tags": ["Golden Temple", "Wagah Border", "Punjabi food", "Sikh heritage"],
     "types": ["Spiritual", "Heritage", "Culture"],
     "description": "Amritsar in Punjab is home to the Golden Temple (Harmandir Sahib), the holiest shrine in Sikhism, with its stunning gold-plated sanctuary reflected in the sacred Amrit Sarovar lake. Also famous for the Jallianwala Bagh memorial, Wagah Border beating retreat ceremony, and rich Punjabi cuisine — lassi, kulcha, langar."},

    # --- Adventure ---
    {"name": "Ladakh", "state": "Jammu & Kashmir", "climate": "Cold desert", "budget": "Premium",
     "best_season": "Summer", "tags": ["high altitude", "monasteries", "Pangong Lake", "biking", "stargazing"],
     "types": ["Adventure", "Spiritual", "Nature"],
     "description": "Ladakh is a high-altitude cold desert landscape in the Himalayas with the stunning Pangong Tso Lake, Nubra Valley sand dunes with Bactrian camels, ancient Buddhist monasteries (Hemis, Thiksey, Diskit), Magnetic Hill, and world-class motorcycling on Khardung La pass. Extraordinary stargazing at night. A bucket-list destination."},
    {"name": "Spiti Valley", "state": "Himachal Pradesh", "climate": "Cold desert", "budget": "Budget",
     "best_season": "Summer", "tags": ["high altitude", "monasteries", "remote", "offroad", "stargazing"],
     "types": ["Adventure", "Nature", "Spiritual"],
     "description": "Spiti Valley is a remote cold desert mountain valley in Himachal Pradesh at 12,500 ft, with the ancient Ki Monastery, Dhankar Lake, Chandratal Lake, Pin Valley National Park with snow leopards, and one of the world's highest villages — Hikkim and Komic. A raw, surreal landscape for serious adventurers."},
    {"name": "Meghalaya", "state": "Meghalaya", "climate": "Subtropical highland", "budget": "Budget",
     "best_season": "Monsoon", "tags": ["living root bridges", "caves", "waterfalls", "Cherrapunji", "cleanest village"],
     "types": ["Adventure", "Nature"],
     "description": "Meghalaya, the 'Abode of Clouds', has the world's wettest places at Mawsynram and Cherrapunji, spectacular living root bridges in Nongriat village, Nohkalikai Falls (India's tallest plunge waterfall), Dawki River's crystal-clear water, Mawlyngbna adventure village, and Asia's largest cave system at Mawsmai and Krem Liat Prah."},
    {"name": "Chopta", "state": "Uttarakhand", "climate": "Alpine", "budget": "Budget",
     "best_season": "Summer", "tags": ["Tungnath", "Chandrashila", "rhododendron", "camping", "high altitude trek"],
     "types": ["Adventure", "Nature", "Spiritual"],
     "description": "Chopta is the 'Mini Switzerland of Uttarakhand', a serene meadow at 8,790 ft with the world's highest Shiva temple at Tungnath and the 360-degree Himalayan view from Chandrashila summit. Dense rhododendron and oak forests, camping meadows, and the Deoria Tal lake reflect the Chaukhamba peaks."},

    # --- Wellness & Offbeat ---
    {"name": "Auroville", "state": "Tamil Nadu", "climate": "Tropical", "budget": "Budget",
     "best_season": "Winter", "tags": ["spiritual", "meditation", "Matri Mandir", "sustainable living", "international"],
     "types": ["Wellness", "Spiritual"],
     "description": "Auroville near Pondicherry is an experimental international township and UNESCO-recognised cultural organization built on principles of human unity, with the golden Matri Mandir meditation dome at its centre, organic farms, forests, earth architecture, and a deeply contemplative atmosphere. Unique in the world."},
    {"name": "Ziro Valley", "state": "Arunachal Pradesh", "climate": "Subtropical highland", "budget": "Budget",
     "best_season": "Summer", "tags": ["rice fields", "Apatani tribe", "music festival", "offbeat", "UNESCO nominated"],
     "types": ["Culture", "Nature"],
     "description": "Ziro Valley in Arunachal Pradesh is a UNESCO tentative heritage site with beautiful pine-forested hills, terraced paddy fields, and the unique Apatani tribal culture with traditional nose plugs and facial tattoos. Home to the Ziro Music Festival in September, an offbeat gem in Northeast India."},
    {"name": "Majuli", "state": "Assam", "climate": "Subtropical", "budget": "Budget",
     "best_season": "Winter", "tags": ["river island", "Sattra monasteries", "Vaishnava culture", "Brahmaputra"],
     "types": ["Culture", "Nature"],
     "description": "Majuli in Assam is the world's largest river island on the Brahmaputra, home to Vaishnavite Sattra monasteries preserving Assam's art, culture, dance (Sattriya), and mask-making traditions. Accessible only by ferry, it offers a rare glimpse into a peaceful, traditional Assamese way of life with migratory birds."},
    {"name": "Dzukou Valley", "state": "Nagaland", "climate": "Temperate highland", "budget": "Budget",
     "best_season": "Monsoon", "tags": ["alpine meadows", "Dzukou lily", "camping", "trek", "offbeat Northeast"],
     "types": ["Adventure", "Nature"],
     "description": "Dzukou Valley on the Nagaland-Manipur border is a stunning high-altitude valley famous for the endemic Dzukou lily that blooms in July, rolling green meadows, bamboo forests, and a challenging but rewarding 2-day trek. One of Northeast India's most beautiful and least-visited natural treasures."},
]


def _fetch_geonames_data() -> list[dict]:
    """Loads GeoNames India data from local IN.zip or downloads it. Filters for tourism-relevant features."""
    zip_path = Path("IN.zip")
    
    try:
        if zip_path.exists():
            print("Using local GeoNames India data (IN.zip)...")
            z = zipfile.ZipFile(zip_path)
        else:
            url = "https://download.geonames.org/export/dump/IN.zip"
            print("Downloading GeoNames India data (IN.zip)...")
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
        
        geonames_list = []
        # Tourism-relevant feature codes
        tourist_codes = {
            'TMPL', 'FT', 'PAL', 'MNMT', 'ANS', 'MSTY', 'CH', 'RELI', 
            'FALL', 'BEAC', 'LGN', 'LK', 
            'PRK', 'RESV', 'WLS', 'NAT', 
            'PK', 'VAL', 'CONE' 
        }
        
        with z.open("IN.txt") as f:
            # Efficient line-by-line reading
            for line in f:
                row = line.decode('utf-8').split('\t')
                if len(row) < 15: continue
                
                name = row[1]
                feature_code = row[7]
                state_code = row[10]
                
                if feature_code in tourist_codes:
                    state_name = STATE_MAPPING.get(state_code, f"Admin {state_code}")
                    
                    # Basic description
                    desc_map = {
                        'TMPL': "ancient temple and spiritual site",
                        'FT': "historical fort with defensive architecture",
                        'PAL': "magnificent royal palace",
                        'BEAC': "scenic coastal beach and relaxation spot",
                        'FALL': "beautiful natural waterfall and picnic spot",
                        'PRK': "lush green park and nature reserve",
                        'PK': "majestic mountain peak with panoramic views"
                    }
                    type_desc = desc_map.get(feature_code, "notable geographical and tourist landmark")
                    
                    geonames_list.append({
                        "name": name,
                        "state": state_name,
                        "climate": "Varies by season",
                        "budget": "Budget",
                        "best_season": "October to March",
                        "tags": ['Nature/Heritage', feature_code],
                        "types": ['GeoNames', feature_code],
                        "description": f"{name} is a {type_desc} located in {state_name}. It attracts visitors for its unique regional characteristics and historical/natural significance."
                    })
                    
                    # Stop early once we have enough to fulfill the 200-2000 requirement
                    if len(geonames_list) >= 1000:
                        break
                    
        print(f"Extracted {len(geonames_list)} tourism-relevant spots.")
        return geonames_list
    except Exception as e:
        print(f"Error fetching GeoNames: {e}")
        return []

def _get_wikipedia_attractions() -> list[dict]:
    """
    Returns a list of high-quality tourist attractions typically found in Wikipedia's 
    'List of tourist attractions in [state]' pages.
    """
    wiki_data = [
        {"name": "Ajanta Caves", "state": "Maharashtra", "climate": "Continental", "budget": "Budget", "best_season": "Winter", 
         "tags": ["UNESCO", "caves", "ancient art", "Buddhism"], "types": ["Heritage"],
         "description": "The Ajanta Caves are 30 rock-cut Buddhist cave monuments which date from the 2nd century BCE to about 480 CE in Aurangabad district. A UNESCO World Heritage site famous for its ancient paintings and sculptures."},
        {"name": "Ellora Caves", "state": "Maharashtra", "climate": "Continental", "budget": "Budget", "best_season": "Winter", 
         "tags": ["UNESCO", "caves", "Kailasa Temple", "monastic"], "types": ["Heritage"],
         "description": "Ellora is a UNESCO World Heritage site featuring Hindu, Buddhist and Jain monuments, including the largest single monolithic rock excavation in the world, the Great Kailasa temple."},
        {"name": "Brihadisvara Temple", "state": "Tamil Nadu", "climate": "Tropical", "budget": "Budget", "best_season": "Winter", 
         "tags": ["Chola", "UNESCO", "Tanjore", "temple architecture"], "types": ["Heritage", "Spiritual"],
         "description": "The Brihadisvara Temple at Thanjavur is a Hindu temple dedicated to Shiva. It is one of the largest South Indian temples and an exemplary example of fully realized Dravidian architecture, part of the UNESCO World Heritage Site 'Great Living Chola Temples'."},
        {"name": "Meenakshi Amman Temple", "state": "Tamil Nadu", "climate": "Tropical", "budget": "Budget", "best_season": "Winter", 
         "tags": ["Madurai", "gopurams", "sculpture", "Spiritual"], "types": ["Heritage", "Spiritual"],
         "description": "The Meenakshi Amman Temple is a historic Hindu temple located on the southern bank of the Vaigai River in the temple city of Madurai, famous for its towering gopurams and detailed sculptures."},
        {"name": "Jaisalmer Fort", "state": "Rajasthan", "climate": "Arid", "budget": "Mid-range", "best_season": "Winter", 
         "tags": ["Golden Fort", "Thar Desert", "UNESCO", "haverlis"], "types": ["Heritage", "Adventure"],
         "description": "Jaisalmer Fort, situated in the city of Jaisalmer, is believed to be one of the very few 'living forts' in the world. It is a UNESCO World Heritage Site and looks stunning with its yellow sandstone walls rising from the desert sands."},
        {"name": "Sun Temple Konark", "state": "Odisha", "climate": "Tropical coastal", "budget": "Budget", "best_season": "Winter", 
         "tags": ["UNESCO", "Sun Temple", "stone chariot", "architecture"], "types": ["Heritage"],
         "description": "The Konark Sun Temple is a 13th-century CE Sun Temple at Konark about 35 kilometres northeast from Puri on the coastline of Odisha. Shaped like a giant chariot, it is famous for its intricate stone carvings."},
        # More could be added to reach 2000 total items when combined with GeoNames
    ]
    return wiki_data


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _model


# FAISS index is used for similarity search instead of manual _cosine_similarity


def _gemini_batch_why(query: str, places: list[dict], api_key: str = "") -> list[str]:
    """Ask Gemini for justifications for a list of places in one go to stay under rate limits."""
    actual_key = api_key or GEMINI_API_KEY
    if not actual_key:
        return [_fallback_why(query, p) for p in places]
    
    max_retries = 3
    retry_delay = 2 # seconds
    
    genai.configure(api_key=actual_key)
    
    for attempt in range(max_retries):
        try:
            model = genai.GenerativeModel("gemini-2.0-flash")
            
            places_str = "\n".join([f"- {p['name']}, {p['state']}" for p in places])
            prompt = (
                f"A traveller is looking for: \"{query}\"\n"
                f"For each of the following destinations, provide a 1-sentence warm justification (max 30 words each) "
                f"explaining why it's a good match for them. Return ONLY the justifications, one per line.\n"
                f"Destinations:\n{places_str}"
            )
            
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=600,
                    temperature=0.7,
                )
            )
            
            full_text = response.text.strip()
            
            # Split by lines and clean
            justifications = [line.strip("- ").strip() for line in full_text.split("\n") if line.strip()]
            
            # Ensure we have enough justifications
            while len(justifications) < len(places):
                justifications.append(_fallback_why(query, places[len(justifications)]))
                
            print(f"DEBUG: Batch Gemini API call successful for {len(places)} places")
            return justifications[:len(places)]
            
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "Quota exceeded" in error_msg:
                print(f"DEBUG: Gemini API Quota exceeded. Falling back to rule-based justifications.")
                return [_fallback_why(query, p) for p in places]
                
            if attempt < max_retries - 1:
                print(f"DEBUG: Attempt {attempt+1} failed ({e}). Retrying...")
                time.sleep(retry_delay)
                retry_delay *= 2
                continue
            print(f"DEBUG: Batch Gemini API call failed after {max_retries} attempts: {e}")
            return [_fallback_why(query, p) for p in places]
    
    return [_fallback_why(query, p) for p in places]


def _fallback_why(query: str, place: dict) -> str:
    tags = ", ".join(place.get("tags", [])[:3])
    return f"{place['name']} matches your query with its {tags} — perfect for {place['best_season'].lower()} travel in {place['state']}."


class TripRecommender:
    def __init__(self):
        self.destinations = self._load_catalogue()
        self._build_embeddings()
        self._build_faiss_index()

    def _load_catalogue(self) -> list[dict]:
        """Loads from cache or builds the catalogue from curated + geonames."""
        if CATALOGUE_PATH.exists():
            try:
                with open(CATALOGUE_PATH, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        
        # Build fresh
        print("Building catalogue from curated, Wikipedia-style lists, and refined GeoNames...")
        data = list(CURATED_DESTINATIONS)
        
        # Add Wikipedia enriched attractions
        wiki_data = _get_wikipedia_attractions()
        data.extend(wiki_data)
        
        # Add filtered geonames
        geonames = _fetch_geonames_data()
        data.extend(geonames)
        
        print(f"Total catalogue size: {len(data)} destinations.")
        
        # Save to cache
        with open(CATALOGUE_PATH, 'w') as f:
            json.dump(data, f, indent=2)
            
        return data

    def _build_embeddings(self):
        global _embeddings
        if EMBEDDINGS_PATH.exists():
            try:
                _embeddings = np.load(str(EMBEDDINGS_PATH))
                # Validate shape
                if _embeddings.shape[0] == len(self.destinations):
                    return
            except Exception:
                pass

        model = _get_model()
        texts = [d["description"] for d in self.destinations]
        _embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        np.save(str(EMBEDDINGS_PATH), _embeddings)

    def _build_faiss_index(self):
        """Initializes a FAISS IndexFlatIP (Inner Product) for cosine similarity."""
        import faiss
        d = _embeddings.shape[1]
        # FAISS IndexFlatIP expects float32 and works as cosine similarity if vectors are normalized
        self.index = faiss.IndexFlatIP(d)
        self.index.add(_embeddings.astype('float32'))

    def recommend(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[dict] = None,
        api_key: str = "",
    ) -> list[dict]:
        model = _get_model()
        # FAISS search requires float32 and (1, d) shape
        q_emb = model.encode([query], normalize_embeddings=True).astype('float32')

        # Search index to get ranked candidates
        # We search a larger number to allow for filtering, or just search all for small datasets
        n_total = len(self.destinations)
        all_similarities, all_indices = self.index.search(q_emb, n_total)
        
        all_similarities = all_similarities[0]
        all_indices = all_indices[0]

        results = []
        for i in range(n_total):
            idx = all_indices[i]
            score = all_similarities[i]
            
            if score < 0 and i >= top_k: # Minimal similarity threshold
                 break
                 
            dest = self.destinations[idx]

            # Apply filters
            if filters:
                if filters.get("state") and dest["state"] != filters["state"]:
                    continue
                if filters.get("budget") and dest.get("budget") != filters["budget"]:
                    continue
                if filters.get("season") and filters["season"].lower() not in dest.get("best_season", "").lower() and dest.get("best_season") != "All year":
                    continue
            
            res = dict(dest)
            res["score"] = float(score)
            results.append(res)
            
            if len(results) >= top_k:
                break
            
        # Batch generate justifications to stay under Rate Limits (avoiding 429 errors)
        if results:
            justifications = _gemini_batch_why(query, results, api_key=api_key)
            for i, res in enumerate(results):
                res["why"] = justifications[i]

        print(f"DEBUG [Gemini]: {justifications}")

        return results

    def get_states(self) -> list[str]:
        return sorted(set(d["state"] for d in self.destinations))

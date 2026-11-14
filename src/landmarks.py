"""
Human-readable names for real venues.

TSMC2014 has venue ids, categories and coordinates but no names. For a readable demo, each venue is named
"<category> · <neighbourhood>", and the most-visited matching venue near a famous landmark gets the landmark's
name (matched by location and category, e.g. the busiest "Bridge" venue within 400 m of the Brooklyn Bridge).
Landmark labels are therefore inferred, and the demo says so.
"""
import numpy as np
import pandas as pd

# name, lat, lon, radius_m, allowed categories (substring match, lower case)
LANDMARKS = {
    "NYC": [
        ("Times Square", 40.7580, -73.9855, 250, ["plaza", "neighborhood", "other great outdoors", "landmark"]),
        ("Central Park", 40.7829, -73.9654, 1500, ["park"]),
        ("Statue of Liberty", 40.6892, -74.0445, 400, ["monument", "landmark", "historic", "island"]),
        ("Brooklyn Bridge", 40.7061, -73.9969, 500, ["bridge"]),
        ("Manhattan Bridge", 40.7075, -73.9908, 400, ["bridge"]),
        ("Williamsburg Bridge", 40.7134, -73.9724, 500, ["bridge"]),
        ("Empire State Building", 40.7484, -73.9857, 120, ["landmark", "scenic", "building"]),
        ("Rockefeller Center", 40.7587, -73.9787, 200, ["plaza", "landmark", "building"]),
        ("Grand Central Terminal", 40.7527, -73.9772, 200, ["train station", "subway"]),
        ("Penn Station", 40.7506, -73.9935, 200, ["train station"]),
        ("Port Authority Bus Terminal", 40.7570, -73.9903, 200, ["bus station"]),
        ("Madison Square Garden", 40.7505, -73.9934, 150, ["stadium", "arena", "concert", "basketball"]),
        ("Yankee Stadium", 40.8296, -73.9262, 400, ["stadium", "baseball"]),
        ("Citi Field", 40.7571, -73.8458, 400, ["stadium", "baseball"]),
        ("The Metropolitan Museum of Art", 40.7794, -73.9632, 200, ["museum"]),
        ("Museum of Modern Art (MoMA)", 40.7614, -73.9776, 150, ["museum"]),
        ("American Museum of Natural History", 40.7813, -73.9740, 250, ["museum"]),
        ("9/11 Memorial", 40.7115, -74.0134, 250, ["memorial", "monument", "landmark", "plaza"]),
        ("The High Line", 40.7480, -74.0048, 900, ["park"]),
        ("Chelsea Market", 40.7424, -74.0061, 120, ["food", "market", "mall"]),
        ("Bryant Park", 40.7536, -73.9832, 200, ["park"]),
        ("Union Square", 40.7359, -73.9911, 200, ["park", "plaza"]),
        ("Washington Square Park", 40.7308, -73.9973, 200, ["park"]),
        ("Madison Square Park", 40.7420, -73.9877, 200, ["park"]),
        ("Prospect Park", 40.6602, -73.9690, 1200, ["park"]),
        ("Coney Island", 40.5749, -73.9859, 900, ["beach", "theme park", "neighborhood"]),
        ("JFK Airport", 40.6413, -73.7781, 2500, ["airport"]),
        ("LaGuardia Airport", 40.7769, -73.8740, 1500, ["airport"]),
        ("Barclays Center", 40.6826, -73.9754, 200, ["arena", "stadium", "concert"]),
        ("Staten Island Ferry", 40.7013, -74.0132, 300, ["boat", "ferry", "harbor", "pier"]),
    ],
    "TKY": [
        ("Shinjuku Station", 35.6896, 139.7006, 350, ["train station", "subway"]),
        ("Shibuya Station", 35.6580, 139.7016, 300, ["train station", "subway"]),
        ("Tokyo Station", 35.6812, 139.7671, 350, ["train station", "subway"]),
        ("Ikebukuro Station", 35.7295, 139.7109, 300, ["train station", "subway"]),
        ("Shinagawa Station", 35.6285, 139.7388, 300, ["train station", "subway"]),
        ("Ueno Station", 35.7138, 139.7773, 300, ["train station", "subway"]),
        ("Akihabara Station", 35.6984, 139.7731, 250, ["train station", "subway"]),
        ("Ginza", 35.6717, 139.7650, 350, ["subway", "train station", "neighborhood", "department store"]),
        ("Senso-ji Temple", 35.7148, 139.7967, 300, ["temple", "shrine", "historic", "landmark"]),
        ("Tokyo Skytree", 35.7101, 139.8107, 300, ["scenic", "landmark", "tower", "mall"]),
        ("Tokyo Tower", 35.6586, 139.7454, 250, ["scenic", "landmark", "tower"]),
        ("Shibuya Crossing", 35.6595, 139.7005, 120, ["plaza", "road", "street", "neighborhood", "intersection"]),
        ("Meiji Jingu Shrine", 35.6764, 139.6993, 600, ["shrine", "temple", "park"]),
        ("Harajuku (Takeshita St.)", 35.6716, 139.7031, 250, ["neighborhood", "street", "clothing", "plaza"]),
        ("Yoyogi Park", 35.6717, 139.6949, 500, ["park"]),
        ("Ueno Park", 35.7156, 139.7745, 500, ["park", "zoo"]),
        ("Shinjuku Gyoen", 35.6852, 139.7100, 600, ["garden", "park"]),
        ("Imperial Palace", 35.6852, 139.7528, 900, ["garden", "palace", "park", "historic", "landmark"]),
        ("Tsukiji Market", 35.6655, 139.7707, 350, ["market", "fish", "seafood"]),
        ("Tokyo Dome", 35.7056, 139.7519, 250, ["stadium", "baseball", "arena", "concert"]),
        ("Roppongi Hills", 35.6604, 139.7292, 250, ["mall", "building", "plaza"]),
        ("Odaiba", 35.6298, 139.7754, 1200, ["beach", "mall", "park", "neighborhood"]),
        ("Haneda Airport", 35.5494, 139.7798, 2500, ["airport"]),
        ("Narita Airport", 35.7720, 140.3929, 3000, ["airport"]),
        ("Tokyo Big Sight", 35.6301, 139.7944, 300, ["convention", "event"]),
        ("Yasukuni Shrine", 35.6941, 139.7436, 250, ["shrine", "temple"]),
        ("Kabukicho", 35.6946, 139.7030, 300, ["neighborhood", "nightlife", "street"]),
    ],
}

NEIGHBOURHOODS = {
    "NYC": {"Midtown": (40.7549, -73.9840), "Times Sq": (40.7580, -73.9855), "Hell's Kitchen": (40.7638, -73.9918),
            "Chelsea": (40.7465, -74.0014), "Flatiron": (40.7410, -73.9897), "Murray Hill": (40.7479, -73.9757),
            "Greenwich Village": (40.7336, -74.0027), "East Village": (40.7265, -73.9815), "SoHo": (40.7233, -74.0030),
            "Lower East Side": (40.7150, -73.9843), "Financial District": (40.7075, -74.0113),
            "Tribeca": (40.7163, -74.0086), "Upper West Side": (40.7870, -73.9754),
            "Upper East Side": (40.7736, -73.9566), "Harlem": (40.8116, -73.9465), "Washington Heights": (40.8417, -73.9394),
            "Williamsburg": (40.7081, -73.9571), "Downtown Brooklyn": (40.6928, -73.9903), "Park Slope": (40.6710, -73.9814),
            "Bushwick": (40.6944, -73.9213), "Bed-Stuy": (40.6872, -73.9418), "Flatbush": (40.6409, -73.9624),
            "Bay Ridge": (40.6262, -74.0329), "Astoria": (40.7644, -73.9235), "Long Island City": (40.7447, -73.9485),
            "Flushing": (40.7675, -73.8331), "Jackson Heights": (40.7557, -73.8831), "Jamaica": (40.7027, -73.7890),
            "The Bronx": (40.8448, -73.8648), "Staten Island": (40.5795, -74.1502), "Jersey City": (40.7178, -74.0431),
            "Hoboken": (40.7440, -74.0324), "Newark": (40.7357, -74.1724)},
    "TKY": {"Shinjuku": (35.6938, 139.7034), "Shibuya": (35.6618, 139.7041), "Harajuku": (35.6702, 139.7027),
            "Ebisu": (35.6467, 139.7101), "Meguro": (35.6339, 139.7157), "Roppongi": (35.6628, 139.7314),
            "Akasaka": (35.6727, 139.7366), "Shimbashi": (35.6662, 139.7583), "Ginza": (35.6717, 139.7650),
            "Marunouchi": (35.6812, 139.7671), "Nihonbashi": (35.6840, 139.7745), "Kanda": (35.6918, 139.7709),
            "Akihabara": (35.6984, 139.7731), "Ueno": (35.7138, 139.7773), "Asakusa": (35.7119, 139.7967),
            "Oshiage": (35.7101, 139.8107), "Ikebukuro": (35.7295, 139.7109), "Takadanobaba": (35.7128, 139.7038),
            "Iidabashi": (35.7020, 139.7450), "Shinagawa": (35.6285, 139.7388), "Gotanda": (35.6262, 139.7236),
            "Odaiba": (35.6298, 139.7754), "Toyosu": (35.6550, 139.7960), "Kinshicho": (35.6969, 139.8145),
            "Nakano": (35.7074, 139.6659), "Koenji": (35.7052, 139.6496), "Kichijoji": (35.7030, 139.5796),
            "Shimokitazawa": (35.6614, 139.6681), "Futako-Tamagawa": (35.6116, 139.6268), "Omori": (35.5886, 139.7279),
            "Kawasaki": (35.5313, 139.6969), "Yokohama": (35.4658, 139.6223), "Saitama": (35.8617, 139.6455),
            "Chiba": (35.6074, 140.1065), "Kita-Senju": (35.7497, 139.8049), "Kameari": (35.7662, 139.8476),
            "Machida": (35.5423, 139.4466), "Tachikawa": (35.6980, 139.4137), "Hachioji": (35.6558, 139.3389)},
}


def _hav_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371000.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def name_venues(venues: pd.DataFrame, city: str) -> pd.DataFrame:
    """venues: columns venueCategory, lat, lon, n (check-ins). Adds venueName, hood, landmark."""
    v = venues.copy()
    hoods = NEIGHBOURHOODS[city]
    hn = list(hoods)
    hl = np.array([hoods[h] for h in hn])
    d = _hav_m(v["lat"].to_numpy()[:, None], v["lon"].to_numpy()[:, None], hl[None, :, 0], hl[None, :, 1])
    v["hood"] = np.array(hn)[d.argmin(1)]
    v["landmark"] = ""
    cat_l = v["venueCategory"].str.lower().to_numpy()
    taken = set()
    for name, lat, lon, r, cats in LANDMARKS[city]:
        dist = _hav_m(v["lat"].to_numpy(), v["lon"].to_numpy(), lat, lon)
        ok = (dist <= r) & np.array([any(c in s for c in cats) for s in cat_l])
        cand = v.index[ok & ~v.index.isin(taken)]
        if len(cand) == 0:
            continue
        best = v.loc[cand, "n"].idxmax()
        v.at[best, "landmark"] = name
        taken.add(best)
    short = v["venueCategory"].str.replace(r"\s*/\s*", " / ", regex=True).str.replace("  ", " ")
    v["venueName"] = np.where(v["landmark"] != "", v["landmark"], short + " · " + v["hood"])
    # disambiguate repeated names with a running number (most visited first)
    v = v.sort_values("n", ascending=False)
    dup = v.groupby("venueName").cumcount()
    cnt = v.groupby("venueName")["venueName"].transform("size")
    v["venueName"] = np.where(cnt > 1, v["venueName"] + " #" + (dup + 1).astype(str), v["venueName"])
    return v.sort_index()

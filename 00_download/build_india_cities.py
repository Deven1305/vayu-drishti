"""
Builds datasets/00_reference/india_cities.csv — the canonical all-India target
list every point-based downloader (Open-Meteo, forecast, etc.) iterates over.

Coverage (tiered so the pipeline can prioritise):
  tier 1 = 8 major metros (the demo cities)
  tier 2 = state / UT capitals
  tier 3 = NCAP non-attainment cities + other million-plus urban centres

Coordinates are city-centre lat/lon (WGS84). This is a curated, hand-verified
list of ~130 cities — comprehensive enough to represent "all India" urban air
quality while keeping every coordinate accurate. To go district-wise later,
swap this for a districts-centroid file (see fetch_boundaries.py output).

Usage:  python build_india_cities.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "datasets" / "00_reference" / "india_cities.csv"

# (city, state/UT, lat, lon, tier)  -- tier 1 metros, 2 capitals, 3 NCAP/other
CITIES: list[tuple[str, str, float, float, int]] = [
    # ---- tier 1: metros ----
    ("Delhi", "Delhi", 28.6139, 77.2090, 1),
    ("Mumbai", "Maharashtra", 19.0760, 72.8777, 1),
    ("Kolkata", "West Bengal", 22.5726, 88.3639, 1),
    ("Chennai", "Tamil Nadu", 13.0827, 80.2707, 1),
    ("Bengaluru", "Karnataka", 12.9716, 77.5946, 1),
    ("Hyderabad", "Telangana", 17.3850, 78.4867, 1),
    ("Ahmedabad", "Gujarat", 23.0225, 72.5714, 1),
    ("Pune", "Maharashtra", 18.5204, 73.8567, 1),
    # ---- tier 2: state / UT capitals (not already above) ----
    ("Jaipur", "Rajasthan", 26.9124, 75.7873, 2),
    ("Lucknow", "Uttar Pradesh", 26.8467, 80.9462, 2),
    ("Bhopal", "Madhya Pradesh", 23.2599, 77.4126, 2),
    ("Patna", "Bihar", 25.5941, 85.1376, 2),
    ("Raipur", "Chhattisgarh", 21.2514, 81.6296, 2),
    ("Ranchi", "Jharkhand", 23.3441, 85.3096, 2),
    ("Bhubaneswar", "Odisha", 20.2961, 85.8245, 2),
    ("Thiruvananthapuram", "Kerala", 8.5241, 76.9366, 2),
    ("Panaji", "Goa", 15.4909, 73.8278, 2),
    ("Gandhinagar", "Gujarat", 23.2156, 72.6369, 2),
    ("Chandigarh", "Chandigarh", 30.7333, 76.7794, 2),
    ("Shimla", "Himachal Pradesh", 31.1048, 77.1734, 2),
    ("Dehradun", "Uttarakhand", 30.3165, 78.0322, 2),
    ("Srinagar", "Jammu & Kashmir", 34.0837, 74.7973, 2),
    ("Jammu", "Jammu & Kashmir", 32.7266, 74.8570, 2),
    ("Amaravati", "Andhra Pradesh", 16.5730, 80.3570, 2),
    ("Itanagar", "Arunachal Pradesh", 27.0844, 93.6053, 2),
    ("Dispur", "Assam", 26.1433, 91.7898, 2),
    ("Imphal", "Manipur", 24.8170, 93.9368, 2),
    ("Shillong", "Meghalaya", 25.5788, 91.8933, 2),
    ("Aizawl", "Mizoram", 23.7271, 92.7176, 2),
    ("Kohima", "Nagaland", 25.6751, 94.1086, 2),
    ("Agartala", "Tripura", 23.8315, 91.2868, 2),
    ("Gangtok", "Sikkim", 27.3389, 88.6065, 2),
    ("Puducherry", "Puducherry", 11.9416, 79.8083, 2),
    ("Port Blair", "Andaman & Nicobar", 11.6234, 92.7265, 2),
    ("Kavaratti", "Lakshadweep", 10.5593, 72.6358, 2),
    ("Silvassa", "Dadra & Nagar Haveli", 20.2738, 73.0140, 2),
    ("Leh", "Ladakh", 34.1526, 77.5771, 2),
    # ---- tier 3: NCAP non-attainment + million-plus + key polluted cities ----
    ("Kanpur", "Uttar Pradesh", 26.4499, 80.3319, 3),
    ("Ghaziabad", "Uttar Pradesh", 28.6692, 77.4538, 3),
    ("Noida", "Uttar Pradesh", 28.5355, 77.3910, 3),
    ("Meerut", "Uttar Pradesh", 28.9845, 77.7064, 3),
    ("Agra", "Uttar Pradesh", 27.1767, 78.0081, 3),
    ("Varanasi", "Uttar Pradesh", 25.3176, 82.9739, 3),
    ("Allahabad", "Uttar Pradesh", 25.4358, 81.8463, 3),
    ("Bareilly", "Uttar Pradesh", 28.3670, 79.4304, 3),
    ("Moradabad", "Uttar Pradesh", 28.8386, 78.7733, 3),
    ("Aligarh", "Uttar Pradesh", 27.8974, 78.0880, 3),
    ("Gorakhpur", "Uttar Pradesh", 26.7606, 83.3732, 3),
    ("Firozabad", "Uttar Pradesh", 27.1591, 78.3958, 3),
    ("Faridabad", "Haryana", 28.4089, 77.3178, 3),
    ("Gurugram", "Haryana", 28.4595, 77.0266, 3),
    ("Rohtak", "Haryana", 28.8955, 76.6066, 3),
    ("Panipat", "Haryana", 29.3909, 76.9635, 3),
    ("Hisar", "Haryana", 29.1492, 75.7217, 3),
    ("Yamunanagar", "Haryana", 30.1290, 77.2674, 3),
    ("Ludhiana", "Punjab", 30.9010, 75.8573, 3),
    ("Amritsar", "Punjab", 31.6340, 74.8723, 3),
    ("Jalandhar", "Punjab", 31.3260, 75.5762, 3),
    ("Patiala", "Punjab", 30.3398, 76.3869, 3),
    ("Bathinda", "Punjab", 30.2110, 74.9455, 3),
    ("Khanna", "Punjab", 30.7050, 76.2220, 3),
    ("Nagpur", "Maharashtra", 21.1458, 79.0882, 3),
    ("Nashik", "Maharashtra", 19.9975, 73.7898, 3),
    ("Aurangabad", "Maharashtra", 19.8762, 75.3433, 3),
    ("Solapur", "Maharashtra", 17.6599, 75.9064, 3),
    ("Kolhapur", "Maharashtra", 16.7050, 74.2433, 3),
    ("Navi Mumbai", "Maharashtra", 19.0330, 73.0297, 3),
    ("Thane", "Maharashtra", 19.2183, 72.9781, 3),
    ("Chandrapur", "Maharashtra", 19.9615, 79.2961, 3),
    ("Akola", "Maharashtra", 20.7002, 77.0082, 3),
    ("Amravati", "Maharashtra", 20.9374, 77.7796, 3),
    ("Jodhpur", "Rajasthan", 26.2389, 73.0243, 3),
    ("Kota", "Rajasthan", 25.2138, 75.8648, 3),
    ("Udaipur", "Rajasthan", 24.5854, 73.7125, 3),
    ("Alwar", "Rajasthan", 27.5530, 76.6346, 3),
    ("Bikaner", "Rajasthan", 28.0229, 73.3119, 3),
    ("Bhiwadi", "Rajasthan", 28.2107, 76.8606, 3),
    ("Surat", "Gujarat", 21.1702, 72.8311, 3),
    ("Vadodara", "Gujarat", 22.3072, 73.1812, 3),
    ("Rajkot", "Gujarat", 22.3039, 70.8022, 3),
    ("Bhavnagar", "Gujarat", 21.7645, 72.1519, 3),
    ("Jamnagar", "Gujarat", 22.4707, 70.0577, 3),
    ("Indore", "Madhya Pradesh", 22.7196, 75.8577, 3),
    ("Gwalior", "Madhya Pradesh", 26.2183, 78.1828, 3),
    ("Jabalpur", "Madhya Pradesh", 23.1815, 79.9864, 3),
    ("Ujjain", "Madhya Pradesh", 23.1765, 75.7885, 3),
    ("Sagar", "Madhya Pradesh", 23.8388, 78.7378, 3),
    ("Dewas", "Madhya Pradesh", 22.9676, 76.0534, 3),
    ("Coimbatore", "Tamil Nadu", 11.0168, 76.9558, 3),
    ("Madurai", "Tamil Nadu", 9.9252, 78.1198, 3),
    ("Tiruchirappalli", "Tamil Nadu", 10.7905, 78.7047, 3),
    ("Salem", "Tamil Nadu", 11.6643, 78.1460, 3),
    ("Tirunelveli", "Tamil Nadu", 8.7139, 77.7567, 3),
    ("Thoothukudi", "Tamil Nadu", 8.7642, 78.1348, 3),
    ("Mysuru", "Karnataka", 12.2958, 76.6394, 3),
    ("Hubballi", "Karnataka", 15.3647, 75.1240, 3),
    ("Belagavi", "Karnataka", 15.8497, 74.4977, 3),
    ("Kalaburagi", "Karnataka", 17.3297, 76.8343, 3),
    ("Davanagere", "Karnataka", 14.4644, 75.9218, 3),
    ("Ballari", "Karnataka", 15.1394, 76.9214, 3),
    ("Vijayawada", "Andhra Pradesh", 16.5062, 80.6480, 3),
    ("Visakhapatnam", "Andhra Pradesh", 17.6868, 83.2185, 3),
    ("Guntur", "Andhra Pradesh", 16.3067, 80.4365, 3),
    ("Nellore", "Andhra Pradesh", 14.4426, 79.9865, 3),
    ("Kurnool", "Andhra Pradesh", 15.8281, 78.0373, 3),
    ("Rajamahendravaram", "Andhra Pradesh", 17.0005, 81.8040, 3),
    ("Warangal", "Telangana", 17.9689, 79.5941, 3),
    ("Nizamabad", "Telangana", 18.6725, 78.0941, 3),
    ("Kochi", "Kerala", 9.9312, 76.2673, 3),
    ("Kozhikode", "Kerala", 11.2588, 75.7804, 3),
    ("Thrissur", "Kerala", 10.5276, 76.2144, 3),
    ("Kollam", "Kerala", 8.8932, 76.6141, 3),
    ("Kannur", "Kerala", 11.8745, 75.3704, 3),
    ("Howrah", "West Bengal", 22.5958, 88.2636, 3),
    ("Durgapur", "West Bengal", 23.5204, 87.3119, 3),
    ("Asansol", "West Bengal", 23.6739, 86.9524, 3),
    ("Siliguri", "West Bengal", 26.7271, 88.3953, 3),
    ("Haldia", "West Bengal", 22.0667, 88.0698, 3),
    ("Barrackpore", "West Bengal", 22.7642, 88.3776, 3),
    ("Dhanbad", "Jharkhand", 23.7957, 86.4304, 3),
    ("Jamshedpur", "Jharkhand", 22.8046, 86.2029, 3),
    ("Bokaro", "Jharkhand", 23.6693, 86.1511, 3),
    ("Gaya", "Bihar", 24.7955, 84.9994, 3),
    ("Muzaffarpur", "Bihar", 26.1209, 85.3647, 3),
    ("Bhagalpur", "Bihar", 25.2445, 86.9718, 3),
    ("Cuttack", "Odisha", 20.4625, 85.8828, 3),
    ("Rourkela", "Odisha", 22.2604, 84.8536, 3),
    ("Angul", "Odisha", 20.8400, 85.1018, 3),
    ("Talcher", "Odisha", 20.9490, 85.2168, 3),
    ("Guwahati", "Assam", 26.1445, 91.7362, 3),
    ("Nagaon", "Assam", 26.3467, 92.6840, 3),
    ("Dibrugarh", "Assam", 27.4728, 94.9120, 3),
    ("Korba", "Chhattisgarh", 22.3595, 82.7501, 3),
    ("Bhilai", "Chhattisgarh", 21.1938, 81.3509, 3),
    ("Durg", "Chhattisgarh", 21.1904, 81.2849, 3),
    ("Haridwar", "Uttarakhand", 29.9457, 78.1642, 3),
    ("Kashipur", "Uttarakhand", 29.2104, 78.9619, 3),
    ("Rishikesh", "Uttarakhand", 30.0869, 78.2676, 3),
]


def main() -> None:
    df = pd.DataFrame(CITIES, columns=["city", "state", "lat", "lon", "tier"])
    df = df.drop_duplicates(subset=["city", "state"]).reset_index(drop=True)
    df["city_slug"] = (
        df["city"].str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
    )
    df = df[["city", "city_slug", "state", "lat", "lon", "tier"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df)} cities -> {OUT}")
    print(df["tier"].value_counts().sort_index().to_string())
    print("\nStates covered:", df["state"].nunique())


if __name__ == "__main__":
    main()

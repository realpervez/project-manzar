import click
import googlemaps
import ee
import os
import shutil
import requests
import numpy as np
import cv2
from sklearn.cluster import KMeans
import concurrent.futures
import time
from tqdm import tqdm

# --- CONFIGURATION ---
# ⚠️ REPLACE WITH YOUR ACTUAL KEY
GOOGLE_MAPS_API_KEY = "AIzaSyDRjfcY0oQ51497QeuIhaGtdBXRHqszIo0" 
OUTPUT_DIR = 'output/'
# ---------------------

class EarthEngineManager:
    def __init__(self):
        try:
            ee.Initialize()
            print("✅ [GEE] Google Earth Engine initialized.")
        except Exception as e:
            print(f"❌ [GEE] Initialization failed: {e}")
            exit()

    def search_locations(self, query):
        gmaps = googlemaps.Client(key=GOOGLE_MAPS_API_KEY)
        try:
            return gmaps.geocode(query)
        except Exception as e:
            print(f"❌ [Maps] Error searching location: {e}")
            return []

    def prepare_sentinel_objects(self, lat, lon, year):
        """Creates GEE Image Objects (Lazy Evaluation)."""
        point = ee.Geometry.Point([lon, lat])
        roi = point.buffer(6000).bounds() 

        collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                      .filterBounds(roi)
                      .filterDate(f'{year}-01-01', f'{year}-12-31')
                      .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20)))

        image = collection.median().clip(roi)

        # 1. Visual Layer
        vis_params = {'min': 0, 'max': 3000, 'bands': ['B4', 'B3', 'B2']}
        vis_img = image.visualize(**vis_params)

        # 2. NDBI Layer
        ndbi = image.normalizedDifference(['B11', 'B8']).rename('ndbi')
        ndbi_img = ndbi.visualize(min=-0.5, max=0.5, palette=['black', 'white'])

        return vis_img, ndbi_img, roi

    def prepare_water_mask_object(self, lat, lon):
        point = ee.Geometry.Point([lon, lat])
        roi = point.buffer(6000).bounds() 
        water_layer = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("max_extent").clip(roi)
        return water_layer.visualize(min=0, max=1, palette=['black', 'white'])

class GrowthAnalyzer:
    def fetch_layer_with_pbar(self, name, ee_image, roi, pbar):
        """
        Worker function that updates the PRE-EXISTING progress bar.
        """
        try:
            # PHASE 1: COMPUTATION
            pbar.set_description(f"{name:<12} 🛰️  Gen")
            
            url = ee_image.getDownloadURL({
                'region': roi, 
                'scale': 10, 
                'format': 'png'
            })
            
            # PHASE 2: DOWNLOAD
            pbar.set_description(f"{name:<12} ⬇️  Load")
            
            resp = requests.get(url, stream=True)
            total_size = int(resp.headers.get('content-length', 0))
            
            # Switch to byte-counting mode if size is known
            if total_size > 0:
                pbar.reset(total=total_size)
                block_size = 1024
                data_buffer = bytearray()
                for data in resp.iter_content(block_size):
                    data_buffer.extend(data)
                    pbar.update(len(data))
            else:
                # Fallback if no size given (just fill bar)
                data_buffer = resp.content
                pbar.update(pbar.total - pbar.n)

            # PHASE 3: DECODE
            arr = np.asarray(data_buffer, dtype="uint8")
            img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
            
            # Final Success State
            pbar.set_description(f"{name:<12} ✅ Ready")
            # Ensure bar is full 100%
            if pbar.n < pbar.total:
                pbar.update(pbar.total - pbar.n)
            
            return name, img

        except Exception as e:
            pbar.set_description(f"{name:<12} ❌ Error")
            return name, None

    def save_visual(self, img_data, filepath):
        if img_data is not None:
            if img_data.shape[2] == 4:
                img_data = cv2.cvtColor(img_data, cv2.COLOR_BGRA2BGR)
            cv2.imwrite(filepath, img_data)

    def calculate_chaos_mask(self, visual_image):
        if visual_image.shape[2] == 4:
            gray = cv2.cvtColor(visual_image, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(visual_image, cv2.COLOR_BGR2GRAY)

        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(grad_x, grad_y)
        chaos_map = cv2.GaussianBlur(magnitude, (9, 9), 0)
        _, chaos_mask = cv2.threshold(chaos_map, 35, 255, cv2.THRESH_BINARY)
        return chaos_mask.astype(np.uint8)

    def analyze_growth_ml(self, ndbi_old_raw, ndbi_new_raw, visual_new, water_mask_img):
        print("\n🧠 [ML] Processing Data & Verifying Structures...")

        # Masks
        if ndbi_old_raw.shape[2] == 4:
            mask_old = ndbi_old_raw[:, :, 3]
            val_old = ndbi_old_raw[:, :, 0]
        else:
            mask_old = np.ones_like(ndbi_old_raw[:,:,0]) * 255
            val_old = ndbi_old_raw

        if ndbi_new_raw.shape[2] == 4:
            mask_new = ndbi_new_raw[:, :, 3]
            val_new = ndbi_new_raw[:, :, 0]
        else:
            mask_new = np.ones_like(ndbi_new_raw[:,:,0]) * 255
            val_new = ndbi_new_raw

        common_mask = cv2.bitwise_and(mask_old, mask_new)
        non_zero_mask = cv2.bitwise_and(cv2.threshold(val_old, 1, 255, cv2.THRESH_BINARY)[1],
                                        cv2.threshold(val_new, 1, 255, cv2.THRESH_BINARY)[1])
        final_valid_mask = cv2.bitwise_and(common_mask, non_zero_mask)

        # Difference & ML
        diff = cv2.subtract(val_new, val_old)
        diff = cv2.bitwise_and(diff, diff, mask=final_valid_mask)

        flat_diff = diff.reshape((-1, 1))
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        labels = kmeans.fit_predict(flat_diff)
        centers = kmeans.cluster_centers_

        growth_cluster_index = np.argmax(centers)
        label_image = labels.reshape(diff.shape)
        candidate_growth_mask = np.zeros_like(label_image, dtype=np.uint8)
        candidate_growth_mask[label_image == growth_cluster_index] = 255

        # Verification
        structure_mask = self.calculate_chaos_mask(visual_new)
        
        if water_mask_img.shape[2] == 4:
             water_mask_single = water_mask_img[:, :, 0]
        else:
             water_mask_single = water_mask_img
        _, water_binary = cv2.threshold(water_mask_single, 127, 255, cv2.THRESH_BINARY)
        land_mask = cv2.bitwise_not(water_binary)

        confirmed_growth = cv2.bitwise_and(candidate_growth_mask, structure_mask)
        confirmed_growth = cv2.bitwise_and(confirmed_growth, land_mask)
        final_mask = cv2.bitwise_and(confirmed_growth, confirmed_growth, mask=final_valid_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Statistics
        total_analyzeable_land_mask = cv2.bitwise_and(final_valid_mask, land_mask)
        total_land_pixels = cv2.countNonZero(total_analyzeable_land_mask)
        growth_pixels = cv2.countNonZero(final_mask)
        
        pixel_area_sqm = 100 
        growth_area_sqkm = (growth_pixels * pixel_area_sqm) / 1_000_000
        
        growth_index = 0
        if total_land_pixels > 0:
            growth_index = (growth_pixels / total_land_pixels) * 100
            
        stats = {
            "growth_index": growth_index,
            "area_sqkm": growth_area_sqkm,
            "pixels": growth_pixels
        }

        return final_mask, stats

    def blend_results_hotspot(self, visual_img, mask, output_path):
        if visual_img.shape[2] == 4:
            bg = cv2.cvtColor(visual_img, cv2.COLOR_BGRA2BGR)
        else:
            bg = visual_img.copy()

        if not np.any(mask > 0):
             cv2.imwrite(output_path, bg)
             return

        heatmap_blur = cv2.GaussianBlur(mask, (101, 101), 0)
        heatmap_blur = cv2.normalize(heatmap_blur, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        red_overlay = np.zeros_like(bg)
        red_overlay[:] = [0, 0, 255]

        alpha = heatmap_blur.astype(float) / 255.0
        alpha = np.clip(alpha * 1.5, 0, 1.0)
        alpha_3ch = cv2.merge([alpha, alpha, alpha])

        foreground = red_overlay.astype(float)
        background = bg.astype(float)
        blended = background * (1.0 - alpha_3ch) + foreground * alpha_3ch
        
        cv2.imwrite(output_path, blended.astype(np.uint8))

    def print_report(self, location, date1, date2, stats, elapsed_time):
        RED = "\033[91m"
        GREEN = "\033[92m"
        YELLOW = "\033[93m"
        BOLD = "\033[1m"
        RESET = "\033[0m"

        print("\n" + "="*60)
        print(f"{BOLD}📊  URBAN GROWTH ANALYTICS REPORT: {location.upper()}{RESET}")
        print("="*60)
        print(f"📅  Period:         {date1} - {date2}")
        print(f"⏱️  Analysis Time:  {elapsed_time:.2f} seconds")
        print("-" * 60)
        
        ugi = stats['growth_index']
        if ugi < 1.0:
            status = f"{GREEN}● LOW GROWTH{RESET}"
            desc = "Minimal urbanization detected. Development is within sustainable limits."
        elif ugi < 5.0:
            status = f"{YELLOW}● MODERATE EXPANSION{RESET}"
            desc = "Steady development observed. Infrastructure appears to be keeping pace."
        else:
            status = f"{RED}● RAPID URBANIZATION{RESET}"
            desc = "High-velocity land conversion detected. Critical monitoring advised."

        hectares_lost = stats['area_sqkm'] * 100

        print(f"{BOLD}📈  GROWTH METRICS{RESET}")
        print(f"    • Urban Growth Index (UGI):  {BOLD}{ugi:.2f}%{RESET}")
        print(f"      (Percentage of available land converted to buildings)")
        print(f"    • New Built-Up Area:         {BOLD}{stats['area_sqkm']:.3f} km²{RESET}")
        print("")
        print(f"{BOLD}🌿  ENVIRONMENTAL IMPACT{RESET}")
        print(f"    • Natural Land Converted:    {YELLOW}~{hectares_lost:.1f} Hectares{RESET}")
        print(f"      (Estimated vegetation/soil replaced by impervious surfaces)")
        print("-" * 60)
        print(f"{BOLD}💡  INSIGHT SUMMARY{RESET}")
        print(f"    {status}")
        print(f"    {desc}")
        print("="*60 + "\n")

@click.command()
@click.option('--location', prompt='📍 Enter a location to search for', help='Search query')
def main(location):
    total_start = time.time()
    
    if os.path.exists(OUTPUT_DIR): shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)
    
    ee_mgr = EarthEngineManager()
    analyzer = GrowthAnalyzer()

    # --- 1. SEARCH ---
    print(f"\n🔍 Searching for '{location}'...")
    candidates = ee_mgr.search_locations(location)
    if not candidates:
        print("❌ No locations found.")
        return

    print("\n📍 Found potential locations:")
    display_limit = min(len(candidates), 5)
    for i in range(display_limit):
        print(f"  {i + 1}. {candidates[i]['formatted_address']}")

    choice = click.prompt(f"\n👉 Pick a location (1-{display_limit})", type=int, default=1)
    if choice < 1 or choice > display_limit: choice = 1
    selected = candidates[choice - 1]
    
    lat = selected['geometry']['location']['lat']
    lng = selected['geometry']['location']['lng']
    formatted_name = selected['formatted_address']
    
    print(f"\n✅ Selected: {formatted_name}")

    # --- 2. PREPARE OBJECTS ---
    print("🛠️  Initializing high-resolution satellite tasks...")
    vis_20, ndbi_20, roi = ee_mgr.prepare_sentinel_objects(lat, lng, 2020)
    vis_25, ndbi_25, _ = ee_mgr.prepare_sentinel_objects(lat, lng, 2025)
    water_mask = ee_mgr.prepare_water_mask_object(lat, lng)

    tasks = [
        ('2020_vis', vis_20, roi),
        ('2020_ndbi', ndbi_20, roi),
        ('2025_vis', vis_25, roi),
        ('2025_ndbi', ndbi_25, roi),
        ('water_mask', water_mask, roi)
    ]

    # --- 3. PARALLEL EXECUTION WITH STABLE PROGRESS BARS ---
    print(f"⬇️  Starting parallel data acquisition...\n")
    
    images = {}
    
    # 1. Initialize all progress bars BEFORE starting threads
    #    {bar:10} is the magic command for exactly 10 blocks
    bars = []
    for i, (name, _, _) in enumerate(tasks):
        pbar = tqdm(total=100, position=i, desc=f"{name:<12} ⏳ Wait", 
                   bar_format="{desc} {percentage:3.0f}%|{bar:10}|", 
                   colour='green', leave=True)
        bars.append(pbar)

    # 2. Start Threads
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        future_to_task = {
            executor.submit(analyzer.fetch_layer_with_pbar, name, img, r, bars[i]): name 
            for i, (name, img, r) in enumerate(tasks)
        }
        
        for future in concurrent.futures.as_completed(future_to_task):
            name, data = future.result()
            if data is not None:
                images[name] = data

    # 3. Cleanup bars
    for pbar in bars:
        pbar.close()

    print("\n") 

    if len(images) < 5:
        print("❌ Critical downloads failed. Aborting.")
        return

    # Save Visuals
    analyzer.save_visual(images['2020_vis'], os.path.join(OUTPUT_DIR, '2020_visual.jpg'))
    analyzer.save_visual(images['2025_vis'], os.path.join(OUTPUT_DIR, '2025_visual.jpg'))
    cv2.imwrite(os.path.join(OUTPUT_DIR, 'Water_Exclusion_Mask.jpg'), images['water_mask'])

    # --- 4. ANALYSIS ---
    mask, stats = analyzer.analyze_growth_ml(
        images['2020_ndbi'], 
        images['2025_ndbi'], 
        images['2025_vis'], 
        images['water_mask']
    )

    # --- 5. REPORTING ---
    analyzer.blend_results_hotspot(images['2025_vis'], mask, os.path.join(OUTPUT_DIR, 'Growth_Analysis_Hotspot.jpg'))
    
    total_end = time.time()
    elapsed = total_end - total_start
    
    analyzer.print_report(formatted_name.split(',')[0], "2020", "2025", stats, elapsed)
    
    print(f"✅ Analysis Complete! Files saved to '{OUTPUT_DIR}'")

if __name__ == '__main__':
    main()
"""
Kaggle Dataset Integration Module for Real-World C-UAS Audio/Visual Data
Interfaces with Kaggle API using user credentials.
"""
import os
import json
import pandas as pd

def initialize_kaggle_api():
    """Verifies Kaggle API credentials at ~/.kaggle/kaggle.json."""
    kaggle_json_path = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(kaggle_json_path):
        return False, "Kaggle JSON credentials file not found."
    try:
        import kaggle
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        return True, api
    except Exception as e:
        return False, str(e)


def search_kaggle_drone_datasets(query="drone acoustic detection"):
    """Searches Kaggle for drone detection and classification datasets."""
    success, api_or_err = initialize_kaggle_api()
    if not success:
        print(f"Kaggle API status: {api_or_err}")
        return []
    
    try:
        datasets = api_or_err.dataset_list(search=query)
        results = []
        for ds in datasets[:5]:
            results.append({
                "ref": ds.ref,
                "title": ds.title,
                "size_mb": round(ds.totalBytes / (1024 * 1024), 2) if hasattr(ds, 'totalBytes') else "N/A",
                "downloads": ds.downloadCount
            })
        return results
    except Exception as e:
        print(f"Error querying Kaggle datasets: {e}")
        return []


if __name__ == "__main__":
    ok, status = initialize_kaggle_api()
    print(f"Kaggle Authenticated: {ok}")
    if ok:
        print("Searching Kaggle for C-UAS datasets...")
        found = search_kaggle_drone_datasets("drone detection")
        for item in found:
            print(f"  - [{item['ref']}] {item['title']} ({item['downloads']} downloads)")

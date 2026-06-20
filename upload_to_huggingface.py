#!/usr/bin/env python3
"""
Upload MSMT17_V1 dataset to Hugging Face Hub
Run this once to store dataset permanently (free unlimited storage)
"""
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi, get_token

def main():
    print("=" * 70)
    print("MSMT17_V1 → Hugging Face Hub Upload")
    print("=" * 70)
    
    # Check HF credentials
    token = get_token()
    if not token:
        print("\n❌ Hugging Face token not found!")
        print("\n📝 Steps:")
        print("  1. Go to: https://huggingface.co/settings/tokens")
        print("  2. Create new token (read+write)")
        print("  3. Copy token")
        print("  4. Run: huggingface-cli login")
        print("  5. Paste token when prompted")
        print("  6. Run this script again")
        return False
    
    # Get username
    api = HfApi()
    try:
        user_info = api.whoami(token=token)
        username = user_info['name']
        print(f"\n✓ Logged in as: {username}")
    except Exception as e:
        print(f"\n❌ Error authenticating: {e}")
        return False
    
    # Dataset path
    dataset_root = Path("C:/Users/Dhruv/OneDrive/Desktop/New Projeecct/MSMT17_V1")
    if not dataset_root.exists():
        print(f"\n❌ Dataset not found at: {dataset_root}")
        return False
    
    # Count files
    train_count = len(list((dataset_root / "train").glob("*")))
    test_count = len(list((dataset_root / "test").glob("*")))
    print(f"\n📊 Dataset info:")
    print(f"   Train IDs: {train_count}")
    print(f"   Test IDs: {test_count}")
    print(f"   Total size: ~30GB")
    
    # Repo name
    repo_id = f"{username}/msmt17-reid-dataset"
    print(f"\n📤 Will upload to: https://huggingface.co/datasets/{repo_id}")
    
    # Confirm
    response = input("\n⚠️  Upload will take 1-2 hours. Continue? (y/n): ").strip().lower()
    if response != 'y':
        print("Cancelled.")
        return False
    
    # Upload
    print("\n⏳ Uploading (this will take a while)...")
    try:
        api.create_repo(
            repo_id=repo_id,
            repo_type="dataset",
            exist_ok=True,
            private=False
        )
        
        api.upload_folder(
            folder_path=str(dataset_root),
            repo_id=repo_id,
            repo_type="dataset"
        )
        
        print(f"\n✅ Upload complete!")
        print(f"\n📍 Dataset URL: https://huggingface.co/datasets/{repo_id}")
        print(f"\n📝 Use in Colab:")
        print(f"   from huggingface_hub import snapshot_download")
        print(f"   dataset = snapshot_download(repo_id='{repo_id}')")
        return True
        
    except Exception as e:
        print(f"\n❌ Upload failed: {e}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

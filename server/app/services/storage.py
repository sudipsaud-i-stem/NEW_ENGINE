"""
Cloud Storage Service
======================
Handles file uploads/downloads to R2/S3-compatible storage.
"""

import os
import io
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin

from app.config import settings


class StorageService:
    """
    Cloud storage service for R2/S3-compatible object storage.
    Falls back to local storage if not configured.
    """
    
    def __init__(self):
        self.client = None
        self.bucket = None
        self.public_url = None
        self.local_fallback = True
        
        self._init_storage()
    
    def _init_storage(self):
        """Initialize cloud storage client."""
        if self._is_placeholder_config():
            print("ℹ️ Cloud storage not configured (placeholder credentials), using local storage")
            return

        if not all([
            settings.S3_ENDPOINT,
            settings.S3_ACCESS_KEY,
            settings.S3_SECRET_KEY
        ]):
            print("ℹ️ Cloud storage not configured, using local storage")
            return
        
        try:
            import boto3
            from botocore.config import Config
            
            self.client = boto3.client(
                "s3",
                endpoint_url=settings.S3_ENDPOINT,
                aws_access_key_id=settings.S3_ACCESS_KEY,
                aws_secret_access_key=settings.S3_SECRET_KEY,
                config=Config(
                    signature_version="s3v4",
                    retries={"max_attempts": 3, "mode": "standard"}
                ),
                region_name="auto"
            )
            
            self.bucket = settings.S3_BUCKET_NAME
            self.public_url = settings.S3_ENDPOINT.replace(
                "https://", f"https://{self.bucket}."
            )
            self.local_fallback = False
            
            # Ensure bucket exists
            self._ensure_bucket()
            
            print("✅ Cloud storage initialized")
            
        except ImportError:
            print("⚠️ boto3 not installed, using local storage")
        except Exception as e:
            print(f"⚠️ Cloud storage init failed: {e}, using local storage")
            self.local_fallback = True
    
    def _is_placeholder_config(self) -> bool:
        """Treat template .env values as unconfigured."""
        placeholders = (
            "your-account",
            "your-access-key",
            "your-secret-key",
        )
        values = (
            settings.S3_ENDPOINT or "",
            settings.S3_ACCESS_KEY or "",
            settings.S3_SECRET_KEY or "",
        )
        return any(p in v for p in placeholders for v in values)
    
    def _ensure_bucket(self):
        """Create bucket if it doesn't exist."""
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except:
            try:
                self.client.create_bucket(Bucket=self.bucket)
                print(f"   Created bucket: {self.bucket}")
            except Exception as e:
                print(f"   Bucket creation failed: {e}")
    
    def is_configured(self) -> bool:
        """Check if cloud storage is configured."""
        return not self.local_fallback and self.client is not None
    
    def upload_file(
        self,
        file_path: str,
        object_key: str,
        content_type: str = "image/png"
    ) -> str:
        """
        Upload file to storage.
        
        Args:
            file_path: Local file path
            object_key: Destination object key
            content_type: MIME type
            
        Returns:
            str: Public URL of uploaded file
        """
        if self.local_fallback:
            # Just return local path
            return file_path
        
        try:
            self.client.upload_file(
                file_path,
                self.bucket,
                object_key,
                ExtraArgs={
                    "ContentType": content_type,
                    "ACL": "public-read"
                }
            )
            
            # Return public URL
            url = f"{self.public_url}/{object_key}"
            return url
            
        except Exception as e:
            print(f"Upload failed: {e}, returning local path")
            return file_path
    
    def upload_bytes(
        self,
        data: bytes,
        object_key: str,
        content_type: str = "image/png"
    ) -> str:
        """
        Upload bytes to storage.
        
        Args:
            data: Byte data
            object_key: Destination object key
            content_type: MIME type
            
        Returns:
            str: Public URL
        """
        if self.local_fallback:
            # Save locally
            local_path = settings.OUTPUTS_DIR / object_key.replace("/", "_")
            with open(local_path, "wb") as f:
                f.write(data)
            return str(local_path)
        
        try:
            self.client.put_object(
                Bucket=self.bucket,
                Key=object_key,
                Body=data,
                ContentType=content_type,
                ACL="public-read"
            )
            
            return f"{self.public_url}/{object_key}"
            
        except Exception as e:
            print(f"Upload failed: {e}")
            local_path = settings.OUTPUTS_DIR / object_key.replace("/", "_")
            with open(local_path, "wb") as f:
                f.write(data)
            return str(local_path)
    
    def download_file(self, object_key: str, local_path: str) -> bool:
        """
        Download file from storage.
        
        Args:
            object_key: Object key in storage
            local_path: Local destination path
            
        Returns:
            bool: Success status
        """
        if self.local_fallback:
            return False
        
        try:
            self.client.download_file(self.bucket, object_key, local_path)
            return True
        except Exception as e:
            print(f"Download failed: {e}")
            return False
    
    def delete_file(self, object_key: str) -> bool:
        """
        Delete file from storage.
        
        Args:
            object_key: Object key to delete
            
        Returns:
            bool: Success status
        """
        if self.local_fallback:
            return False
        
        try:
            self.client.delete_object(Bucket=self.bucket, Key=object_key)
            return True
        except Exception as e:
            print(f"Delete failed: {e}")
            return False
    
    def get_presigned_url(
        self,
        object_key: str,
        expiration: int = 3600
    ) -> Optional[str]:
        """
        Generate presigned URL for temporary access.
        
        Args:
            object_key: Object key
            expiration: URL expiration in seconds
            
        Returns:
            str: Presigned URL or None
        """
        if self.local_fallback:
            return None
        
        try:
            url = self.client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": object_key},
                ExpiresIn=expiration
            )
            return url
        except Exception as e:
            print(f"Presigned URL generation failed: {e}")
            return None

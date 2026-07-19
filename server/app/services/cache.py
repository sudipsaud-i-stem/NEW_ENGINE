"""
Cache Service
==============
Redis-based caching for results and metadata.
"""

import json
import pickle
import hashlib
from typing import Optional, Any, Union
from pathlib import Path

from app.config import settings


class CacheService:
    """
    Caching service using Redis or local fallback.
    Caches processed images and metadata to avoid reprocessing.
    """
    
    def __init__(self):
        self.redis = None
        self.local_cache_dir = settings.TEMP_DIR / "cache"
        self.local_cache_dir.mkdir(parents=True, exist_ok=True)
        self.local_fallback = True
        
        self._init_redis()
    
    def _init_redis(self):
        """Initialize Redis connection."""
        if not settings.REDIS_URL:
            print("ℹ️ Redis not configured, using local cache")
            return
        
        try:
            import redis
            
            self.redis = redis.from_url(
                settings.REDIS_URL,
                decode_responses=False,
                socket_connect_timeout=5,
                socket_timeout=5,
            )
            
            # Test connection
            self.redis.ping()
            self.local_fallback = False
            
            print("✅ Redis cache initialized")
            
        except ImportError:
            print("⚠️ redis-py not installed, using local cache")
        except Exception as e:
            print(f"⚠️ Redis connection failed: {e}, using local cache")
            self.local_fallback = True
    
    def is_configured(self) -> bool:
        """Check if Redis is available."""
        return not self.local_fallback and self.redis is not None
    
    def _make_key(self, *args) -> str:
        """Create cache key from arguments."""
        key_data = "|".join(str(a) for a in args)
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[Any]:
        """
        Get value from cache.
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None
        """
        if not self.local_fallback:
            try:
                data = self.redis.get(key)
                if data:
                    return pickle.loads(data)
            except:
                pass
        
        # Local fallback
        cache_file = self.local_cache_dir / f"{key}.pkl"
        if cache_file.exists():
            try:
                with open(cache_file, "rb") as f:
                    return pickle.load(f)
            except:
                pass
        
        return None
    
    def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None
    ) -> bool:
        """
        Set value in cache.
        
        Args:
            key: Cache key
            value: Value to cache
            ttl: Time to live in seconds
            
        Returns:
            bool: Success status
        """
        ttl = ttl or settings.CACHE_TTL
        
        if not self.local_fallback:
            try:
                data = pickle.dumps(value)
                self.redis.setex(key, ttl, data)
                return True
            except:
                pass
        
        # Local fallback
        try:
            cache_file = self.local_cache_dir / f"{key}.pkl"
            with open(cache_file, "wb") as f:
                pickle.dump(value, f)
            return True
        except Exception as e:
            print(f"Local cache write failed: {e}")
            return False
    
    def get_image(self, key: str) -> Optional[bytes]:
        """
        Get cached image data.
        
        Args:
            key: Cache key
            
        Returns:
            Image bytes or None
        """
        if not self.local_fallback:
            try:
                data = self.redis.get(f"img:{key}")
                return data
            except:
                pass
        
        # Local fallback
        cache_file = self.local_cache_dir / f"img_{key}.bin"
        if cache_file.exists():
            try:
                with open(cache_file, "rb") as f:
                    return f.read()
            except:
                pass
        
        return None
    
    def set_image(
        self,
        key: str,
        image_data: bytes,
        ttl: Optional[int] = None
    ) -> bool:
        """
        Cache image data.
        
        Args:
            key: Cache key
            image_data: Image bytes
            ttl: Time to live
            
        Returns:
            bool: Success status
        """
        ttl = ttl or settings.CACHE_TTL
        
        if not self.local_fallback:
            try:
                self.redis.setex(f"img:{key}", ttl, image_data)
                return True
            except:
                pass
        
        # Local fallback
        try:
            cache_file = self.local_cache_dir / f"img_{key}.bin"
            with open(cache_file, "wb") as f:
                f.write(image_data)
            return True
        except Exception as e:
            print(f"Local image cache write failed: {e}")
            return False
    
    def delete(self, key: str) -> bool:
        """
        Delete cached value.
        
        Args:
            key: Cache key
            
        Returns:
            bool: Success status
        """
        deleted = False
        
        if not self.local_fallback:
            try:
                self.redis.delete(key)
                self.redis.delete(f"img:{key}")
                deleted = True
            except:
                pass
        
        # Also delete local files
        for prefix in ["", "img_"]:
            cache_file = self.local_cache_dir / f"{prefix}{key}.pkl"
            if cache_file.exists():
                cache_file.unlink()
                deleted = True
            cache_file = self.local_cache_dir / f"{prefix}{key}.bin"
            if cache_file.exists():
                cache_file.unlink()
                deleted = True
        
        return deleted
    
    def clear(self) -> bool:
        """
        Clear all cached data.
        
        Returns:
            bool: Success status
        """
        if not self.local_fallback:
            try:
                self.redis.flushdb()
            except:
                pass
        
        # Clear local cache
        try:
            for f in self.local_cache_dir.glob("*"):
                f.unlink()
            return True
        except Exception as e:
            print(f"Cache clear failed: {e}")
            return False
    
    def get_stats(self) -> dict:
        """
        Get cache statistics.
        
        Returns:
            dict: Cache stats
        """
        stats = {
            "backend": "redis" if not self.local_fallback else "local",
        }
        
        if not self.local_fallback:
            try:
                info = self.redis.info()
                stats["used_memory"] = info.get("used_memory_human", "N/A")
                stats["keys"] = self.redis.dbsize()
            except:
                pass
        else:
            # Count local files
            cache_files = list(self.local_cache_dir.glob("*"))
            stats["cached_files"] = len(cache_files)
            stats["cache_dir"] = str(self.local_cache_dir)
        
        return stats

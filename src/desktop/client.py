import os
from urllib.parse import quote
import httpx


class ApiError(Exception):
    pass


class ApiClient:
    def __init__(self, base_url=None, timeout=7):
        self.base_url = (base_url or os.getenv("API_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.timeout = timeout

    def _request(self, method, path, **kwargs):
        try:
            response = httpx.request(method, self.base_url + path, timeout=self.timeout,
                                     trust_env=False, **kwargs)
            data = response.json()
        except httpx.TimeoutException:
            raise ApiError(f"Сервер {self.base_url} не ответил за {self.timeout} с") from None
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            raise ApiError(f"Сервер {self.base_url} недоступен. Проверьте API_URL и запустите "
                           "RUN_API.bat, см. README.") from None
        if response.status_code >= 400:
            detail = data.get("detail", "Ошибка сервера")
            if isinstance(detail, list):
                fields = [str(error["loc"][-1]) for error in detail]
                detail = "Проверьте поля " + ", ".join(fields)
            raise ApiError(f"Ошибка {response.status_code}. {detail}")
        return data

    def health(self):
        return self._request("GET", "/health")

    def group_stats(self, name):
        return self._request("GET", "/groups/" + quote(name, safe="") + "/stats")

    def top_features(self):
        return self._request("GET", "/features/top")

    def predict(self, item):
        return self._request("POST", "/predict", json=item)

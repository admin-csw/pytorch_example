"""
추천 시스템 API 테스트 스크립트
"""
import requests
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_URL = "http://localhost:8000"


def test_health():
    """헬스 체크 테스트"""
    logger.info("\n=== Testing Health Endpoint ===")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200


def test_model_info():
    """모델 정보 테스트"""
    logger.info("\n=== Testing Model Info Endpoint ===")
    response = requests.get(f"{BASE_URL}/model/info")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200


def test_recommendation():
    """추천 테스트"""
    logger.info("\n=== Testing Recommendation Endpoint ===")

    # 샘플 사용자 히스토리
    data = {
        "user_history": [10, 25, 37, 89, 123, 156, 234, 267, 345, 412],
        "top_k": 10,
        "exclude_history": True
    }

    response = requests.post(
        f"{BASE_URL}/recommend",
        json=data,
        headers={"Content-Type": "application/json"}
    )

    print(f"Status: {response.status_code}")

    if response.status_code == 200:
        result = response.json()
        print(f"\nUser History Size: {result['user_history_size']}")
        print(f"\nTop {len(result['recommendations'])} Recommendations:")
        for rec in result['recommendations']:
            print(f"  Rank {rec['rank']}: Item {rec['item_id']} (Score: {rec['score']:.4f})")
            print(f"    Title: {rec['metadata']['title']}")
            print(f"    Category: {rec['metadata']['category']}")
    else:
        print(f"Error: {response.text}")

    return response.status_code == 200


def test_similar_items():
    """유사 아이템 테스트"""
    logger.info("\n=== Testing Similar Items Endpoint ===")

    data = {
        "item_id": 42,
        "top_k": 5
    }

    response = requests.post(
        f"{BASE_URL}/similar_items",
        json=data,
        headers={"Content-Type": "application/json"}
    )

    print(f"Status: {response.status_code}")

    if response.status_code == 200:
        result = response.json()
        print(f"\nQuery Item ID: {result['query_item_id']}")
        print(f"\nTop {len(result['similar_items'])} Similar Items:")
        for item in result['similar_items']:
            print(f"  Rank {item['rank']}: Item {item['item_id']} "
                  f"(Similarity: {item['similarity_score']:.4f})")
            print(f"    Title: {item['metadata']['title']}")
            print(f"    Category: {item['metadata']['category']}")
    else:
        print(f"Error: {response.text}")

    return response.status_code == 200


def test_edge_cases():
    """엣지 케이스 테스트"""
    logger.info("\n=== Testing Edge Cases ===")

    # 빈 히스토리
    logger.info("\n1. Empty user history:")
    data = {"user_history": [], "top_k": 5}
    response = requests.post(f"{BASE_URL}/recommend", json=data)
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        print("✓ Handled empty history gracefully")

    # 잘못된 아이템 ID
    logger.info("\n2. Invalid item ID:")
    data = {"item_id": 999999, "top_k": 5}
    response = requests.post(f"{BASE_URL}/similar_items", json=data)
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        if len(result.get('similar_items', [])) == 0:
            print("✓ Handled invalid item ID gracefully")

    # 매우 많은 추천 요청
    logger.info("\n3. Large top_k:")
    data = {"user_history": [1, 2, 3], "top_k": 100}
    response = requests.post(f"{BASE_URL}/recommend", json=data)
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        print("✓ Handled large top_k gracefully")


if __name__ == "__main__":
    print("="*70)
    print("Testing Recommendation System API")
    print("="*70)
    print("\nMake sure the server is running:")
    print("  python -m uvicorn app.main:app --host 0.0.0.0 --port 8000")
    print("="*70)

    try:
        # 기본 테스트
        success = True
        success &= test_health()
        success &= test_model_info()
        success &= test_recommendation()
        success &= test_similar_items()
        test_edge_cases()

        print("\n" + "="*70)
        if success:
            print("✓ All basic tests passed!")
        else:
            print("✗ Some tests failed")
        print("="*70)

    except requests.exceptions.ConnectionError:
        logger.error("\n✗ Could not connect to server. Make sure it's running!")
    except Exception as e:
        logger.error(f"\n✗ Error during testing: {str(e)}")


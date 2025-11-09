"""
독서 모임 추천 시스템 사용 예제
실제 사용 시나리오를 보여주는 샘플 코드
"""
import requests
import json

# API 서버 URL
BASE_URL = "http://localhost:8000"


def example_1_individual_recommendation():
    """
    예제 1: 개별 회원을 위한 책 추천

    시나리오:
    - 회원이 12권의 책을 읽음
    - 각 책에 대한 평점 제공
    - 읽고 싶은 책 리스트(위시리스트) 있음
    """
    print("\n" + "="*70)
    print("예제 1: 개별 회원 추천")
    print("="*70)

    # 회원의 독서 히스토리
    reading_history = [10, 25, 37, 42, 58, 91, 103, 127, 145, 189, 234, 267]

    # 회원의 평점 (1-5점)
    ratings = {
        10: 5.0,   # 매우 좋음
        25: 4.0,
        37: 4.5,
        42: 3.0,   # 보통
        58: 5.0,
        91: 4.0,
        103: 3.5,
        127: 4.5,
        145: 5.0,
        189: 4.0,
        234: 2.0,  # 별로
        267: 4.5
    }

    # 읽고 싶은 책 (위시리스트)
    wishlist = [50, 78, 115, 200]

    request_data = {
        "member_id": 1,
        "reading_history": reading_history,
        "ratings": ratings,
        "wishlist": wishlist,
        "top_k": 10
    }

    response = requests.post(
        f"{BASE_URL}/book_club/recommend_member",
        json=request_data
    )

    if response.status_code == 200:
        result = response.json()

        print(f"\n회원 ID: {result['member_id']}")
        print(f"읽은 책: {result['reading_history_size']}권")

        # 선호도 분석
        prefs = result['preferences']
        print(f"\n【독서 선호도 분석】")
        print(f"총 독서량: {prefs['total_books_read']}권")
        if prefs['average_rating']:
            print(f"평균 평점: {prefs['average_rating']:.2f}점")
        print("\n선호 장르:")
        for genre_info in prefs['favorite_genres']:
            print(f"  • {genre_info['genre']}: {genre_info['count']}권")

        # 추천 결과
        print(f"\n【추천 책 Top 5】")
        for rec in result['recommendations'][:5]:
            print(f"\n{rec['rank']}. {rec['title']}")
            print(f"   저자: {rec['author']} | 장르: {rec['genre']}")
            print(f"   {rec['published_year']}년 출판 | {rec['pages']}쪽")
            print(f"   추천 점수: {rec['score']:.3f}")
    else:
        print(f"Error: {response.status_code} - {response.text}")


def example_2_group_recommendation():
    """
    예제 2: 독서 모임 그룹 추천

    시나리오:
    - 5명의 회원으로 구성된 독서 모임
    - 각 회원의 독서 히스토리와 평점
    - 다음 모임에서 함께 읽을 책 선정
    """
    print("\n" + "="*70)
    print("예제 2: 독서 모임 그룹 추천")
    print("="*70)

    # 회원들의 데이터
    members_data = [
        {
            "member_id": 1,
            "reading_history": [10, 25, 37, 42, 58],
            "ratings": {10: 5.0, 25: 4.0, 37: 4.5, 42: 3.0, 58: 5.0},
            "wishlist": [50, 78]
        },
        {
            "member_id": 2,
            "reading_history": [15, 30, 45, 60, 75, 90],
            "ratings": {15: 4.0, 30: 5.0, 45: 3.5, 60: 4.5, 75: 4.0, 90: 5.0},
            "wishlist": [100, 115]
        },
        {
            "member_id": 3,
            "reading_history": [5, 20, 35, 50],
            "ratings": {5: 3.0, 20: 4.0, 35: 4.5, 50: 5.0},
            "wishlist": [65, 80, 95]
        },
        {
            "member_id": 4,
            "reading_history": [12, 27, 42, 57, 72, 87, 102],
            "ratings": {12: 4.0, 27: 3.5, 42: 5.0, 57: 4.5, 72: 4.0, 87: 3.0, 102: 4.5},
            "wishlist": []
        },
        {
            "member_id": 5,
            "reading_history": [8, 23, 38, 53, 68],
            "ratings": {8: 5.0, 23: 4.5, 38: 4.0, 53: 5.0, 68: 3.5},
            "wishlist": [85, 100]
        }
    ]

    # 모임에서 이미 함께 읽은 책들
    club_history = [10, 25, 42]

    print(f"\n참여 회원: {len(members_data)}명")
    for member in members_data:
        print(f"  • 회원 {member['member_id']}: {len(member['reading_history'])}권 읽음, "
              f"평균 {sum(member['ratings'].values())/len(member['ratings']):.1f}점")

    print(f"\n모임에서 함께 읽은 책: {len(club_history)}권")

    # 세 가지 집계 방법으로 추천
    methods = {
        "average": "평균 점수 - 모든 회원의 만족도 평균",
        "least_misery": "최소 만족도 - 가장 안 좋아할 사람을 고려",
        "approval_voting": "승인 투표 - 많은 회원이 좋아하는 책"
    }

    for method, description in methods.items():
        print(f"\n【집계 방법: {method}】")
        print(f"설명: {description}")

        request_data = {
            "members_data": members_data,
            "club_history": club_history,
            "top_k": 3,
            "aggregation_method": method
        }

        response = requests.post(
            f"{BASE_URL}/book_club/recommend_group",
            json=request_data
        )

        if response.status_code == 200:
            result = response.json()

            print("\n추천 책:")
            for rec in result['recommendations']:
                print(f"\n{rec['rank']}. {rec['title']} - {rec['author']}")
                print(f"   장르: {rec['genre']} | 점수: {rec['score']:.3f}")
                print(f"   회원 만족도 - 평균: {rec['member_scores']['mean']:.2f}, "
                      f"최소: {rec['member_scores']['min']:.2f}, "
                      f"최대: {rec['member_scores']['max']:.2f}")
        else:
            print(f"Error: {response.status_code}")


def example_3_book_info():
    """
    예제 3: 책 정보 조회
    """
    print("\n" + "="*70)
    print("예제 3: 책 정보 조회")
    print("="*70)

    book_id = 42

    response = requests.get(f"{BASE_URL}/book_club/book/{book_id}")

    if response.status_code == 200:
        result = response.json()
        book = result['book']

        print(f"\n【책 정보】")
        print(f"제목: {book['title']}")
        print(f"저자: {book['author']}")
        print(f"장르: {book['genre']}")
        print(f"출판년도: {book['published_year']}년")
        print(f"페이지: {book['pages']}쪽")
        print(f"ISBN: {book['isbn']}")
        print(f"\n설명: {book['description']}")
    else:
        print(f"Error: {response.status_code}")


def example_4_practical_scenario():
    """
    예제 4: 실전 시나리오 - 새 회원이 첫 책 추천 받기
    """
    print("\n" + "="*70)
    print("예제 4: 새 회원이 처음 책 추천 받기")
    print("="*70)

    # 새 회원이 관심 있는 책만 위시리스트에 추가
    print("\n상황: 독서 모임에 새로 가입한 회원이 있습니다.")
    print("      아직 읽은 책이 없지만, 관심 있는 책들을 선택했습니다.")

    request_data = {
        "member_id": 99,
        "reading_history": [],  # 아직 읽은 책 없음
        "ratings": {},
        "wishlist": [10, 25, 50, 75, 100],  # 관심 있는 책들
        "top_k": 5
    }

    response = requests.post(
        f"{BASE_URL}/book_club/recommend_member",
        json=request_data
    )

    if response.status_code == 200:
        result = response.json()

        print(f"\n관심 책 목록: {len(request_data['wishlist'])}권")
        print("\n이 회원에게 추천하는 책:")

        for rec in result['recommendations']:
            print(f"\n{rec['rank']}. {rec['title']} - {rec['author']}")
            print(f"   장르: {rec['genre']} | 점수: {rec['score']:.3f}")


def main():
    """메인 함수 - 모든 예제 실행"""
    print("\n" + "="*70)
    print("독서 모임 추천 시스템 사용 예제")
    print("="*70)
    print("\n⚠️  주의: 먼저 서버를 실행해주세요:")
    print("   ./run.sh 또는 python -m uvicorn app.main:app --port 8000")
    print("\n그리고 모델을 학습해주세요:")
    print("   python train_book_club.py --epochs 20")
    print("="*70)

    try:
        # 서버 연결 확인
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            health = response.json()
            if not health.get('book_club_recommender_loaded'):
                print("\n⚠️  경고: 독서 모임 추천 모델이 로드되지 않았습니다!")
                print("   먼저 train_book_club.py를 실행하여 모델을 학습시켜주세요.")
                return
            print("\n✓ 서버 연결 성공!")
        else:
            print(f"\n✗ 서버 연결 실패: {response.status_code}")
            return

    except requests.exceptions.ConnectionError:
        print("\n✗ 서버에 연결할 수 없습니다. 서버를 먼저 실행해주세요.")
        return

    # 모든 예제 실행
    example_1_individual_recommendation()
    example_2_group_recommendation()
    example_3_book_info()
    example_4_practical_scenario()

    print("\n" + "="*70)
    print("✓ 모든 예제 실행 완료!")
    print("="*70)


if __name__ == "__main__":
    main()


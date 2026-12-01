"""AI 쉬운 설명 카드: 줄바꿈이 섞인 문장을 문장 단위로 나누고, 숫자 강조·가능성 꼬리표를 붙인다."""
from jeju_agent import ui


def test_ai_explain_joins_wrapped_lines_and_tags_guesses():
    text = ("청소년 버스 탑승 인원은 2025년 9월에 5만 명으로, 작년 같은 기간보다\n크게 줄었어요. "
            "특히 8월부터 급격히 감소했어요.\n이런 변화는 무료화 정책 때문일 수 있어요.")
    out = ui.ai_explain(text).replace("\xa0", " ")  # 숫자·단위 사이 줄바꿈 없는 공백은 글자 비교에서 일반 공백으로
    assert out.count("<li") == 3                                  # 줄바꿈이 아니라 문장 끝에서만 나눔
    assert "<b>2025년 9월</b>" in out and "<b>5만 명</b>" in out
    assert out.count("class='maybe'") == 1                        # 추측 문장 하나에만 '가능성'
    assert "<script" not in ui.ai_explain("<script>alert(1)</script> 값은 3건이에요.")   # 글자는 이스케이프


def test_ai_explain_drops_sentences_with_chinese_characters():
    """로컬 모델이 섞어 쓴 중국어 한자 문장은 빼고, 나머지 문장은 그대로 보여 준다."""
    out = ui.ai_explain("버스 승차가 줄었어요. 최근 월은 날짜가 짧아数据统计에 반영됐어요. 무료화 영향일 수 있어요.")
    assert "数据" not in out and out.count("<li") == 2
    assert ui.ai_explain("数据统计에 반영됐어요.") == ""          # 다 걸러지면 빈 카드 대신 아무것도 그리지 않음


def test_glue_keeps_numbers_with_units_on_one_line():
    """숫자·단위, 연·월 사이 공백만 줄바꿈 없는 공백으로 바꾸고 다른 공백은 그대로 둔다."""
    nb = "\xa0"
    assert ui.glue("2025년 9월에 5.0만 명으로") == f"2025년{nb}9월에 5.0만{nb}명으로"
    assert ui.glue("1,926억 원, 상위 10개") == f"1,926억{nb}원, 상위 10개"     # '상위 10개'는 띄어 쓴 단위가 아님
    assert ui.glue("작년 같은 기간") == "작년 같은 기간"


def test_know_box_puts_event_date_first_and_repeats_break_tail_once():
    """'알아 두세요': 사건 이름이 괄호로 끝나도 '…등)(2026년 5월부터)'처럼 괄호가 겹치지 않고,
    흐름 변화 두 건의 같은 꼬리 문장('정책이나 집계 방식이 바뀐 영향일 수 있어요')은 한 번만 나온다."""
    from jeju_agent.events import Event
    from jeju_agent.facts import BREAK_TAIL
    later = Event("2026-05", None, ("card",), "내국인 관광객 감소세(국내선 좌석 감소·유류할증료 인상 등)", "영향", "출처")
    during = Event("2020-02", "2022-04", ("card",), "코로나19 확산과 사회적 거리두기", "기저효과에 주의해야 합니다.", "출처")
    breaks = ["외국인: 2018년 4월에 그 전 3개월 평균보다 106% 갑자기 늘어난 뒤 그 수준이 이어지고 있어요." + BREAK_TAIL,
              "내국인 관광객: 2020년 2월에 그 전 3개월 평균보다 51% 갑자기 줄어든 뒤 그 수준이 이어지고 있어요." + BREAK_TAIL]
    out = ui.know_box([], breaks, [during], [later], "2018년 1월 ~ 2025년 6월").replace("\xa0", " ")
    assert "등)(2026년" not in out and "2026년 5월부터 내국인 관광객 감소세" in out
    assert "2020년 2월부터 코로나19 확산과 사회적 거리두기 — 기저효과" in out
    assert out.count(BREAK_TAIL.strip()) == 1 and out.count("흐름이 갑자기 바뀐 때") == 2
    # 한 건뿐이면 꼬리 문장을 그대로 둔다
    assert BREAK_TAIL.strip() in ui.know_box([], breaks[:1], [], [], "2025년")


def test_tidy_turns_formal_past_endings_into_haeyo():
    """실제 사례: '감소가 있었습니다·기록했습니다·그쳤습니다·않습니다'가 해요체 화면에 섞였다. 'ㅆ' 받침이 아니면 그대로."""
    from jeju_agent.facts import tidy
    assert tidy("기록했습니다. 그쳤습니다. 대표하지는 않습니다.") == "기록했어요. 그쳤어요. 대표하지는 않아요."
    assert tidy("어렵습니다.") == "어렵습니다."                  # 불규칙 활용은 기계적으로 바꾸지 않음

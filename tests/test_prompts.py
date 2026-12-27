from verdicttree import prompts


def test_read_step():
    assert prompts.read_step("Goal: Find the area.\nWork: $\\frac{6 \\cdot 5}{2} = 15$") == (
        "Find the area.",
        "$\\frac{6 \\cdot 5}{2} = 15$",
    )
    assert prompts.read_step("**Goal:** Add.\n\n**Work:** 1 + 1 = 2") == ("Add.", "1 + 1 = 2")
    assert prompts.read_step("The area is 15.") is None


def test_only_the_first_of_several_steps_is_kept():
    text = "Goal: Add.\nWork: 1 + 1 = 2\n\nGoal: Double it.\nWork: 2 * 2 = 4"
    assert prompts.read_step(text) == ("Add.", "1 + 1 = 2")


def test_read_claims():
    assert prompts.read_claims("- 6*5/2 == 16\n2. `sqrt(4) == 2`\nThat is all.") == ["6*5/2 == 16", "sqrt(4) == 2"]
    assert prompts.read_claims("none") == []


def test_read_judgement_takes_the_last_verdict():
    assert prompts.read_judgement("A verdict: incorrect would be harsh.\n**Verdict: correct**")[0] == 1
    assert prompts.read_judgement("6 * 5 / 2 is 15.\nVerdict: incorrect.") == (-1, "6 * 5 / 2 is 15.")
    assert prompts.read_judgement("Looks fine to me.") is None


def test_a_reward_without_a_verdict_is_not_guessed():
    assert prompts.read_reward(prompts.reward_answer(True, "3 + 4 = 7")) is True
    assert prompts.read_reward(prompts.reward_answer(False)) is False
    assert prompts.read_reward("3 + 4 = 8, so + is fine") is None

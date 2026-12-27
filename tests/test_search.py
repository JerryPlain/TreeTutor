import pytest

from verdicttree.sandbox import Sandbox
from verdicttree.scripted import ScriptedChat, is_right, make_problem
from verdicttree.search import Search, SearchSettings, returns
from verdicttree.tree import Problem, Tree
from verdicttree.verify import Verifier


async def grow(model, problem, **settings) -> Tree:
    async with Sandbox(workers=2) as sandbox:
        return await Search(model, Verifier(model, model, sandbox), SearchSettings(**settings)).run(problem)


def test_returns():
    assert returns([1, 1, 1], 1, 1.0) == [1.0, 1.0, 1.0]
    assert returns([1, -1, 1], -1, 1.0) == [-0.5, 0.0, -1.0]  # after step 1: verdicts average 0, the answer is wrong
    assert returns([1], -1, 1.0) == [-1.0]


async def test_a_model_without_slips_solves_the_problem():
    tree = await grow(ScriptedChat(slip_rate=0), make_problem(3))
    assert {node.outcome for node in tree.nodes if node.answer} == {1}
    assert all(node.verdict == 1 and node.value > 0 for node in tree.nodes[1:])


async def test_the_toy_solver_finds_many_ways_and_they_all_add_up():
    tree = await grow(ScriptedChat(slip_rate=0), make_problem(4, length=6), rounds=10, want_right=99)
    ways = {tuple(step.work for step in path) for path in tree.finished()}
    assert len(ways) > 5 and all(len(way) == 6 for way in ways)


async def test_every_verdict_matches_the_truth():
    for number in range(5):
        tree = await grow(ScriptedChat(slip_rate=0.3, seed=number), make_problem(number))
        assert all((node.verdict == 1) == is_right(node.work) for node in tree.nodes[1:])


async def test_the_tree_is_sound_and_survives_saving(tmp_path):
    tree = await grow(ScriptedChat(slip_rate=0.3), make_problem(1), rounds=12)
    for node in tree.nodes[1:]:
        parent = tree.nodes[node.parent]
        assert node.id in parent.children and node.depth == parent.depth + 1
        assert -1 <= node.value <= 1 and node.visits >= 1
        assert node.answer is None or not node.children
    assert all(len(node.children) <= 3 for node in tree.nodes)
    assert any(node.outcome == 1 for node in tree.nodes) and any(node.outcome == -1 for node in tree.nodes)
    tree.save(tmp_path / "tree.json")
    assert vars(Tree.load(tmp_path / "tree.json").nodes[-1]) == vars(tree.nodes[-1])


async def test_search_prefers_the_branch_that_works():
    tree = Tree(Problem("p", "p", "1"))
    good, bad = tree.add(tree.root, "a", "a", "expansion"), tree.add(tree.root, "b", "b", "expansion")
    tree.root.expanded, tree.root.visits = True, 20
    good.visits, good.total, bad.visits, bad.total = 10, 8.0, 10, -8.0
    import random

    search = Search(None, None, SearchSettings())
    assert search._select(tree, random.Random(0)) is good
    bad.visits, bad.total, good.visits = 1, 0.0, 10_000  # hardly explored: worth another look
    good.total = 0.2 * good.visits
    assert search._select(tree, random.Random(0)) is bad


async def test_every_new_step_is_solved_to_the_end():
    tree = await grow(ScriptedChat(slip_rate=0.4), make_problem(1), rounds=3)
    ends = [node for node in tree.nodes if not node.children]
    assert any(node.born == "expansion" and node.verdict == -1 for node in tree.nodes)
    assert ends and all(node.outcome for node in ends)


@pytest.mark.parametrize("limit", [1, 3])
async def test_depth_limit_ends_the_search(limit):
    tree = await grow(ScriptedChat(slip_rate=0.2), make_problem(2, length=9), max_depth=limit, rounds=50)
    assert max(node.depth for node in tree.nodes) == limit
    assert not tree.finished()

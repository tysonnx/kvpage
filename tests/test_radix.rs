use kvpage::radix::RadixTree;
use kvpage::slab::Slab;

#[test]
fn exact_and_partial_prefix_matches_survive_edge_splitting() {
    let mut tree = RadixTree::new(2).unwrap();
    tree.insert_prefix(&[1, 2, 3, 4, 5, 6], &[10, 11, 12])
        .unwrap();
    let before_split = tree.match_prefix(&[1, 2, 3, 4, 5, 6]);
    assert_eq!(before_split.matched_tokens, 6);
    assert_eq!(before_split.block_ids, vec![10, 11, 12]);

    tree.insert_prefix(&[1, 2, 3, 4, 9, 10], &[10, 11, 13])
        .unwrap();
    let diverged = tree.match_prefix(&[1, 2, 3, 4, 9, 10]);
    assert_eq!(diverged.matched_tokens, 6);
    assert_eq!(diverged.block_ids, vec![10, 11, 13]);

    let partial = tree.match_prefix(&[1, 2, 3, 4, 9, 99]);
    assert_eq!(partial.matched_tokens, 5);
    assert_eq!(partial.block_ids, vec![10, 11]);
}

#[test]
fn match_view_returns_cached_prefix_when_request_extends_past_route() {
    let mut tree = RadixTree::new(2).unwrap();
    tree.insert_prefix(&[1, 2, 3, 4], &[10, 11]).unwrap();

    let matched = tree.match_prefix_view(&[1, 2, 3, 4, 5, 6]).unwrap();

    assert_eq!(matched.matched_tokens, 4);
    assert_eq!(matched.block_count, 2);
    assert_eq!(&matched.block_ids[..matched.block_count], &[10, 11]);
}

#[test]
fn shared_prefix_reuses_blocks_and_forks_on_divergence() {
    let slab = Slab::new(64, 8).unwrap();
    let shared = slab.alloc_block().unwrap();
    let first_tail = slab.alloc_block().unwrap();
    let second_tail = slab.alloc_block().unwrap();
    let mut tree = RadixTree::new(2).unwrap();
    let first = [1, 2, 3, 4];
    let second = [1, 2, 5, 6];
    tree.insert_prefix_owned(&first, &[shared, first_tail], &slab)
        .unwrap();
    tree.insert_prefix_owned(&second, &[shared, second_tail], &slab)
        .unwrap();

    assert_eq!(tree.block_ref_count(shared), 2);
    let copied = tree.fork_block(&first, 0, &slab).unwrap();
    assert_ne!(copied, shared);
    assert_eq!(
        tree.match_prefix(&first).block_ids,
        vec![copied, first_tail]
    );
    assert_eq!(
        tree.match_prefix(&second).block_ids,
        vec![shared, second_tail]
    );
    assert_eq!(slab.metadata(shared).unwrap().ref_count, 2);
    assert_eq!(slab.metadata(copied).unwrap().ref_count, 1);
}

#[test]
fn removal_releases_owned_blocks_and_merges_redundant_nodes() {
    let slab = Slab::new(64, 8).unwrap();
    let first = slab.alloc_block().unwrap();
    let second = slab.alloc_block().unwrap();
    let tail = slab.alloc_block().unwrap();
    let mut tree = RadixTree::new(2).unwrap();
    tree.insert_prefix_owned(&[7, 8, 9, 10], &[first, tail], &slab)
        .unwrap();
    tree.insert_prefix_owned(&[7, 8, 11, 12], &[second, tail], &slab)
        .unwrap();
    let branched_nodes = tree.node_count();

    tree.remove_prefix_owned(&[7, 8, 11, 12], &slab).unwrap();

    assert!(tree.node_count() < branched_nodes);
    assert_eq!(
        tree.match_prefix(&[7, 8, 9, 10]).block_ids,
        vec![first, tail]
    );
    assert_eq!(slab.metadata(second).unwrap().ref_count, 1);
}

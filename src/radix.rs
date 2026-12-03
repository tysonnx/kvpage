use crate::error::{Error, Result};
use crate::slab::{BlockId, Slab};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixMatch {
    pub block_ids: Vec<BlockId>,
    pub matched_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct PrefixMatchView {
    pub block_ids: Arc<[BlockId]>,
    pub block_count: usize,
    pub matched_tokens: usize,
}

#[derive(Clone)]
struct Endpoint {
    offset: usize,
    block_id: BlockId,
    references: usize,
}

#[derive(Default)]
struct Node {
    edge: Vec<u32>,
    endpoints: Vec<Endpoint>,
    children: Vec<Node>,
    preferred_route: Option<Arc<[BlockId]>>,
}

#[derive(Clone)]
struct Route {
    tokens: Vec<u32>,
    block_ids: Arc<[BlockId]>,
}

pub struct RadixTree {
    block_tokens: usize,
    root: Node,
    routes: Vec<Route>,
    route_index: HashMap<Vec<u32>, Arc<[BlockId]>>,
}

impl RadixTree {
    pub fn new(block_tokens: usize) -> Result<Self> {
        if block_tokens == 0 {
            return Err(Error::InvalidInput("block token count must be nonzero"));
        }
        Ok(Self {
            block_tokens,
            root: Node::default(),
            routes: Vec::new(),
            route_index: HashMap::new(),
        })
    }

    pub fn insert_prefix(&mut self, tokens: &[u32], block_ids: &[BlockId]) -> Result<()> {
        self.validate_route(tokens, block_ids)?;
        insert_path(&mut self.root, tokens);
        for (index, &block_id) in block_ids.iter().enumerate() {
            let end = (index + 1) * self.block_tokens;
            add_endpoint(&mut self.root, tokens, end, block_id)?;
        }
        let block_ids: Arc<[BlockId]> = Arc::from(block_ids.to_vec());
        register_route(&mut self.root, tokens, &block_ids);
        self.route_index
            .entry(tokens.to_vec())
            .or_insert_with(|| Arc::clone(&block_ids));
        self.routes.push(Route {
            tokens: tokens.to_vec(),
            block_ids,
        });
        Ok(())
    }

    pub fn insert_prefix_owned(
        &mut self,
        tokens: &[u32],
        block_ids: &[BlockId],
        slab: &Slab,
    ) -> Result<()> {
        self.validate_route(tokens, block_ids)?;
        for (retained, &block_id) in block_ids.iter().enumerate() {
            if let Err(error) = slab.retain(block_id) {
                for &retained_id in &block_ids[..retained] {
                    let _ = slab.release(retained_id);
                }
                return Err(error);
            }
        }
        if let Err(error) = self.insert_prefix(tokens, block_ids) {
            for &block_id in block_ids {
                let _ = slab.release(block_id);
            }
            return Err(error);
        }
        Ok(())
    }

    pub fn match_prefix(&self, tokens: &[u32]) -> PrefixMatch {
        if let Some(route) = self.route_index.get(tokens) {
            return PrefixMatch {
                block_ids: route.to_vec(),
                matched_tokens: tokens.len(),
            };
        }
        let mut matched = PrefixMatch {
            block_ids: Vec::new(),
            matched_tokens: 0,
        };
        let mut node = &self.root;

        while matched.matched_tokens < tokens.len() {
            let next = match node
                .children
                .iter()
                .find(|child| child.edge.first() == tokens.get(matched.matched_tokens))
            {
                Some(child) => child,
                None => break,
            };
            let common = common_prefix(&next.edge, &tokens[matched.matched_tokens..]);
            append_endpoints(next, common, &mut matched.block_ids);
            matched.matched_tokens += common;
            if common != next.edge.len() {
                break;
            }
            node = next;
        }
        matched
    }

    pub fn match_prefix_into(&self, tokens: &[u32], output: &mut [BlockId]) -> (usize, usize) {
        if let Some(route) = self.route_index.get(tokens) {
            let count = route.len().min(output.len());
            output[..count].copy_from_slice(&route[..count]);
            return (count, tokens.len());
        }

        let mut count = 0;
        let mut matched_tokens = 0;
        let mut node = &self.root;
        while matched_tokens < tokens.len() {
            let Some(next) = node
                .children
                .iter()
                .find(|child| child.edge.first() == tokens.get(matched_tokens))
            else {
                break;
            };
            let common = common_prefix(&next.edge, &tokens[matched_tokens..]);
            count = append_endpoints_into(next, common, output, count);
            matched_tokens += common;
            if common != next.edge.len() {
                break;
            }
            node = next;
        }
        (count, matched_tokens)
    }

    pub fn match_prefix_view(&self, tokens: &[u32]) -> Option<PrefixMatchView> {
        if let Some(route) = self.route_index.get(tokens) {
            return Some(PrefixMatchView {
                block_count: tokens.len() / self.block_tokens,
                block_ids: Arc::clone(route),
                matched_tokens: tokens.len(),
            });
        }

        let mut matched_tokens = 0;
        let mut selected_route = None;
        let mut node = &self.root;
        while matched_tokens < tokens.len() {
            let Some(next) = node
                .children
                .iter()
                .find(|child| child.edge.first() == tokens.get(matched_tokens))
            else {
                break;
            };
            let common = common_prefix(&next.edge, &tokens[matched_tokens..]);
            matched_tokens += common;
            if common != 0 {
                if let Some(route) = &next.preferred_route {
                    selected_route = Some(Arc::clone(route));
                }
            }
            if common != next.edge.len() {
                break;
            }
            node = next;
        }
        let block_ids = selected_route?;
        Some(PrefixMatchView {
            block_count: (matched_tokens / self.block_tokens).min(block_ids.len()),
            block_ids,
            matched_tokens,
        })
    }

    pub fn remove_prefix(&mut self, tokens: &[u32]) -> Result<()> {
        let index = self
            .routes
            .iter()
            .position(|route| route.tokens == tokens)
            .ok_or(Error::InvalidState("prefix route not found"))?;
        self.routes.remove(index);
        self.rebuild();
        Ok(())
    }

    pub fn remove_prefix_owned(&mut self, tokens: &[u32], slab: &Slab) -> Result<()> {
        let index = self
            .routes
            .iter()
            .position(|route| route.tokens == tokens)
            .ok_or(Error::InvalidState("prefix route not found"))?;
        let route = self.routes.remove(index);
        self.rebuild();
        for &block_id in route.block_ids.iter() {
            slab.release(block_id)?;
        }
        Ok(())
    }

    pub fn invalidate_block(&mut self, block_id: BlockId) -> usize {
        let old_len = self.routes.len();
        self.routes
            .retain(|route| !route.block_ids.contains(&block_id));
        let removed = old_len - self.routes.len();
        if removed != 0 {
            self.rebuild();
        }
        removed
    }

    pub fn invalidate_block_owned(&mut self, block_id: BlockId, slab: &Slab) -> Result<usize> {
        let mut removed_ids = Vec::new();
        self.routes.retain(|route| {
            if route.block_ids.contains(&block_id) {
                removed_ids.extend_from_slice(&route.block_ids);
                false
            } else {
                true
            }
        });
        let removed = removed_ids.len();
        if removed != 0 {
            self.rebuild();
            for removed_id in removed_ids {
                slab.release(removed_id)?;
            }
        }
        Ok(removed)
    }

    pub fn block_ref_count(&self, block_id: BlockId) -> usize {
        self.routes
            .iter()
            .map(|route| {
                route
                    .block_ids
                    .iter()
                    .filter(|&&candidate| candidate == block_id)
                    .count()
            })
            .sum()
    }

    pub fn replace_one_block(&mut self, old_block_id: BlockId, new_block_id: BlockId) -> bool {
        let Some(route) = self
            .routes
            .iter_mut()
            .find(|route| route.block_ids.contains(&old_block_id))
        else {
            return false;
        };
        let Some(block_index) = route
            .block_ids
            .iter()
            .position(|block_id| *block_id == old_block_id)
        else {
            return false;
        };
        let mut block_ids = route.block_ids.to_vec();
        block_ids[block_index] = new_block_id;
        route.block_ids = Arc::from(block_ids);
        self.rebuild();
        true
    }

    pub fn fork_block(
        &mut self,
        tokens: &[u32],
        block_index: usize,
        slab: &Slab,
    ) -> Result<BlockId> {
        let route_index = self
            .routes
            .iter()
            .position(|route| route.tokens == tokens)
            .ok_or(Error::InvalidState("prefix route not found"))?;
        let block_id = *self.routes[route_index]
            .block_ids
            .get(block_index)
            .ok_or(Error::InvalidInput("block index is outside the route"))?;
        let forked = if self.block_ref_count(block_id) > 1 {
            slab.fork_block(block_id)?
        } else {
            return Ok(block_id);
        };
        let mut block_ids = self.routes[route_index].block_ids.to_vec();
        block_ids[block_index] = forked;
        self.routes[route_index].block_ids = Arc::from(block_ids);
        self.rebuild();
        Ok(forked)
    }

    pub fn node_count(&self) -> usize {
        count_nodes(&self.root)
    }

    fn validate_route(&self, tokens: &[u32], block_ids: &[BlockId]) -> Result<()> {
        if tokens.is_empty() || !tokens.len().is_multiple_of(self.block_tokens) {
            return Err(Error::InvalidInput(
                "route tokens must contain complete blocks",
            ));
        }
        if tokens.len() / self.block_tokens != block_ids.len() {
            return Err(Error::InvalidInput(
                "route token and block counts do not match",
            ));
        }
        Ok(())
    }

    fn rebuild(&mut self) {
        self.root = Node::default();
        self.route_index.clear();
        for route in &self.routes {
            insert_path(&mut self.root, &route.tokens);
            for (index, &block_id) in route.block_ids.iter().enumerate() {
                let end = (index + 1) * self.block_tokens;
                let _ = add_endpoint(&mut self.root, &route.tokens, end, block_id);
            }
            register_route(&mut self.root, &route.tokens, &route.block_ids);
            self.route_index
                .entry(route.tokens.clone())
                .or_insert_with(|| Arc::clone(&route.block_ids));
        }
        normalize(&mut self.root, true);
    }
}

fn insert_path(node: &mut Node, tokens: &[u32]) {
    if tokens.is_empty() {
        return;
    }
    let child_index = node
        .children
        .iter()
        .position(|child| child.edge.first() == tokens.first());
    let Some(child_index) = child_index else {
        node.children.push(Node {
            edge: tokens.to_vec(),
            ..Node::default()
        });
        return;
    };

    let common = common_prefix(&node.children[child_index].edge, tokens);
    if common == node.children[child_index].edge.len() {
        insert_path(&mut node.children[child_index], &tokens[common..]);
        return;
    }

    let old_child = &mut node.children[child_index];
    let old_preferred_route = old_child.preferred_route.clone();
    let suffix = old_child.edge.split_off(common);
    let old_endpoints = std::mem::take(&mut old_child.endpoints);
    let old_children = std::mem::take(&mut old_child.children);
    let mut previous = Node {
        edge: suffix,
        endpoints: Vec::new(),
        children: old_children,
        preferred_route: old_preferred_route,
    };
    for mut endpoint in old_endpoints {
        if endpoint.offset <= common {
            old_child.endpoints.push(endpoint);
        } else {
            endpoint.offset -= common;
            previous.endpoints.push(endpoint);
        }
    }
    old_child.edge = tokens[..common].to_vec();
    old_child.children = vec![previous];
    insert_path(old_child, &tokens[common..]);
}

fn register_route(node: &mut Node, tokens: &[u32], block_ids: &Arc<[BlockId]>) {
    let mut consumed = 0;
    let mut current = node;
    while consumed < tokens.len() {
        let Some(child_index) = current
            .children
            .iter()
            .position(|child| child.edge.first() == tokens.get(consumed))
        else {
            return;
        };
        let child = &mut current.children[child_index];
        let common = common_prefix(&child.edge, &tokens[consumed..]);
        if common == 0 {
            return;
        }
        child
            .preferred_route
            .get_or_insert_with(|| Arc::clone(block_ids));
        consumed += common;
        if common != child.edge.len() {
            return;
        }
        current = child;
    }
}

fn add_endpoint(root: &mut Node, tokens: &[u32], end: usize, block_id: BlockId) -> Result<()> {
    let mut consumed = 0;
    let mut node = root;
    while consumed < end {
        let child_index = node
            .children
            .iter()
            .position(|child| child.edge.first() == tokens.get(consumed))
            .ok_or(Error::InvalidState("route path missing from radix tree"))?;
        let child = &mut node.children[child_index];
        let common = common_prefix(&child.edge, &tokens[consumed..end]);
        if common == 0 || common < child.edge.len() && consumed + common < end {
            return Err(Error::InvalidState(
                "route endpoint crosses an unsplit edge",
            ));
        }
        consumed += common;
        if consumed == end {
            let endpoint = child
                .endpoints
                .iter_mut()
                .find(|entry| entry.offset == common && entry.block_id == block_id);
            if let Some(endpoint) = endpoint {
                endpoint.references += 1;
            } else {
                child.endpoints.push(Endpoint {
                    offset: common,
                    block_id,
                    references: 1,
                });
            }
            return Ok(());
        }
        if common != child.edge.len() {
            return Err(Error::InvalidState("route path crosses an unsplit edge"));
        }
        node = child;
    }
    Err(Error::InvalidState("invalid route endpoint"))
}

fn append_endpoints(node: &Node, matched_edge_tokens: usize, output: &mut Vec<BlockId>) {
    let mut endpoints: Vec<&Endpoint> = node
        .endpoints
        .iter()
        .filter(|endpoint| endpoint.offset <= matched_edge_tokens)
        .collect();
    endpoints.sort_by_key(|endpoint| endpoint.offset);
    let mut previous_offset = None;
    for endpoint in endpoints {
        if previous_offset != Some(endpoint.offset) {
            output.push(endpoint.block_id);
            previous_offset = Some(endpoint.offset);
        }
    }
}

fn append_endpoints_into(
    node: &Node,
    matched_edge_tokens: usize,
    output: &mut [BlockId],
    mut count: usize,
) -> usize {
    for offset in 1..=matched_edge_tokens {
        if let Some(endpoint) = node.endpoints.iter().find(|entry| entry.offset == offset) {
            if count == output.len() {
                break;
            }
            output[count] = endpoint.block_id;
            count += 1;
        }
    }
    count
}

fn common_prefix(left: &[u32], right: &[u32]) -> usize {
    left.iter()
        .zip(right)
        .take_while(|(left_token, right_token)| left_token == right_token)
        .count()
}

fn normalize(node: &mut Node, root: bool) {
    for child in &mut node.children {
        normalize(child, false);
    }
    if !root && node.endpoints.is_empty() && node.children.len() == 1 {
        let mut child = node.children.pop().expect("single child invariant");
        let shift = node.edge.len();
        node.edge.extend(child.edge);
        for endpoint in &mut child.endpoints {
            endpoint.offset += shift;
        }
        node.endpoints = child.endpoints;
        node.children = child.children;
    }
}

fn count_nodes(node: &Node) -> usize {
    1 + node.children.iter().map(count_nodes).sum::<usize>()
}

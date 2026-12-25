//! Compile `"use gpu"` and `"use wasm"` TypeScript kernels in `app.ts` into
//! 7 hardware-specific Wasm binaries (scalar up to 16-wide Relaxed SIMD FMA)
//! with a build-time validated binary emitter, runtime hardware probe, and
//! reusable per-thread linear-memory slab allocator.
use base64::Engine;
use oxc_ast::ast;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use wasmparser::Validator;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TargetId {
    RelaxedFmaU4,
    RelaxedFmaU2,
    RelaxedFmaU1,
    Simd128U4,
    Simd128U2,
    Simd128U1,
    ScalarU1,
}

impl TargetId {
    pub(crate) const ALL: [Self; 7] = [
        Self::RelaxedFmaU4,
        Self::RelaxedFmaU2,
        Self::RelaxedFmaU1,
        Self::Simd128U4,
        Self::Simd128U2,
        Self::Simd128U1,
        Self::ScalarU1,
    ];

    pub(crate) fn slug(self) -> &'static str {
        match self {
            Self::RelaxedFmaU4 => "relaxed-fma-u4",
            Self::RelaxedFmaU2 => "relaxed-fma-u2",
            Self::RelaxedFmaU1 => "relaxed-fma-u1",
            Self::Simd128U4 => "simd128-u4",
            Self::Simd128U2 => "simd128-u2",
            Self::Simd128U1 => "simd128-u1",
            Self::ScalarU1 => "scalar-u1",
        }
    }

    fn simd(self) -> bool {
        !matches!(self, Self::ScalarU1)
    }

    fn relaxed(self) -> bool {
        matches!(self, Self::RelaxedFmaU4 | Self::RelaxedFmaU2 | Self::RelaxedFmaU1)
    }

    fn unroll(self) -> usize {
        match self {
            Self::RelaxedFmaU4 | Self::Simd128U4 => 4,
            Self::RelaxedFmaU2 | Self::Simd128U2 => 2,
            Self::RelaxedFmaU1 | Self::Simd128U1 | Self::ScalarU1 => 1,
        }
    }

    fn width(self) -> usize {
        if self.simd() {
            4 * self.unroll()
        } else {
            1
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledTarget {
    pub(crate) target: TargetId,
    pub(crate) bytes: Vec<u8>,
    pub(crate) asset_path: String,
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledKernel {
    pub(crate) name: String,
    pub(crate) uses_memory: bool,
    pub(crate) targets: Vec<CompiledTarget>,
    pub(crate) wrapper_js: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ParamKind {
    F32Buf,
    F32,
    I32,
}

#[derive(Clone, Debug)]
pub(crate) struct ParamSpec {
    pub(crate) name: String,
    pub(crate) kind: ParamKind,
    pub(crate) written: bool,
}

#[derive(Clone, Debug)]
enum Expr {
    Lit(f32),
    Param(usize),
    IterVar,
    Local(usize),
    Load { buf_param: usize },
    Neg(Box<Expr>),
    Bin { op: BinOp, lhs: Box<Expr>, rhs: Box<Expr> },
    Call { fn_id: MathFn, args: Vec<Expr> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MathFn {
    Abs,
    Sqrt,
    Min,
    Max,
    Sin,
    Cos,
    Fround,
}

#[derive(Clone, Debug)]
enum LoopStmt {
    Let { local_idx: usize, expr: Expr },
    Store { buf_param: usize, expr: Expr },
    Accum { acc_idx: usize, op: BinOp, expr: Expr },
}

#[derive(Clone, Debug)]
struct AccSpec {
    init: f32,
}

#[derive(Clone, Debug)]
struct KernelIR {
    name: String,
    params: Vec<ParamSpec>,
    count_param: usize,
    accs: Vec<AccSpec>,
    loop_locals: usize,
    loop_stmts: Vec<LoopStmt>,
    return_kind: ReturnKind,
}

#[derive(Clone, Debug)]
enum ReturnKind {
    Acc(usize),
    Param(usize),
    Lit(f32),
}

/// Returns true if the function body starts with `"use gpu"` or `"use wasm"`.
pub(crate) fn has_gpu_directive(func: &ast::Function<'_>) -> bool {
    let Some(body) = &func.body else {
        return false;
    };
    if let Some(first) = body.directives.first() {
        let d = first.directive.as_str();
        if d == "use gpu" || d == "use wasm" {
            return true;
        }
    }
    if let Some(ast::Statement::ExpressionStatement(es)) = body.statements.first() {
        if let ast::Expression::StringLiteral(lit) = &es.expression {
            let s = lit.value.as_str();
            if matches!(s, Some("use gpu" | "use wasm")) {
                return true;
            }
        }
    }
    false
}

/// Compile a `"use gpu"` / `"use wasm"` TypeScript function into 7 validated Wasm binaries
/// and a synchronous hardware-probing JS wrapper.
pub(crate) fn compile_function(
    func: &ast::Function<'_>,
    exported: bool,
) -> Result<CompiledKernel, String> {
    let ir = lower_function(func)?;
    let mut targets = Vec::with_capacity(TargetId::ALL.len());
    for target in TargetId::ALL {
        let bytes = emit_wasm(&ir, target)?;
        validate_wasm(&bytes, target)?;
        let hash = format!("{:x}", Sha256::digest(&bytes));
        let asset_path = format!(
            "assets/gpu/{}.{}.{}.wasm",
            ir.name,
            target.slug(),
            &hash[..8]
        );
        targets.push(CompiledTarget {
            target,
            bytes,
            asset_path,
        });
    }
    let uses_memory = ir.params.iter().any(|p| p.kind == ParamKind::F32Buf);
    let wrapper_js = emit_wrapper_js(&ir, &targets, exported);
    Ok(CompiledKernel {
        name: ir.name,
        uses_memory,
        targets,
        wrapper_js,
    })
}

/// Shared zero-dependency runtime emitted once at the top of an `app.mjs` module
/// when at least one `"use gpu"` / `"use wasm"` kernel is compiled.
pub(crate) fn runtime_header_js() -> &'static str {
    r#"const __exactGpuState = {
  mem: new WebAssembly.Memory({ initial: 1024, maximum: 4096 }),
  slabOffset: 0,
  slabReuses: 0,
  slabAllocs: 0,
  instances: new Map(),
  picked: null,
};
function __exactB64(s) {
  const b = atob(s);
  const u = new Uint8Array(b.length);
  for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
  return u;
}
function __exactGpuEnsure(bytesNeeded) {
  const cur = __exactGpuState.mem.buffer.byteLength;
  if (bytesNeeded <= cur) return;
  const pages = Math.ceil((bytesNeeded - cur) / 65536);
  __exactGpuState.mem.grow(pages);
  __exactGpuState.slabAllocs++;
}
function __exactGpuSelect(name, variants) {
  let cached = __exactGpuState.instances.get(name);
  if (cached) return cached;
  for (let i = 0; i < variants.length; i++) {
    const v = variants[i];
    const bytes = __exactB64(v[3]);
    if (WebAssembly.validate(bytes)) {
      const mod = new WebAssembly.Module(bytes);
      const inst = new WebAssembly.Instance(mod, { env: { memory: __exactGpuState.mem } });
      cached = { fn: inst.exports[name], target: v[0], width: v[1], relaxedFma: v[2], bytes: bytes.length };
      __exactGpuState.instances.set(name, cached);
      if (!__exactGpuState.picked) __exactGpuState.picked = { target: v[0], width: v[1], relaxedFma: v[2], bytes: bytes.length };
      return cached;
    }
  }
  throw new Error("No supported WebAssembly target for " + name);
}
export function __exactGpuAlloc(length) {
  const byteLen = length * 4;
  const aligned = (__exactGpuState.slabOffset + 15) & ~15;
  __exactGpuEnsure(aligned + byteLen);
  __exactGpuState.slabOffset = aligned + byteLen;
  __exactGpuState.slabAllocs++;
  const view = new Float32Array(__exactGpuState.mem.buffer, aligned, length);
  view.__exactPtr = aligned;
  view.__exactMem = __exactGpuState.mem;
  return view;
}
export function __exactGpuProbe() {
  return {
    target: __exactGpuState.picked ? __exactGpuState.picked.target : "pending",
    width: __exactGpuState.picked ? __exactGpuState.picked.width : 0,
    relaxedFma: __exactGpuState.picked ? __exactGpuState.picked.relaxedFma : false,
    slabReuses: __exactGpuState.slabReuses,
    slabAllocs: __exactGpuState.slabAllocs,
  };
}
"#
}

pub(crate) fn collect_assets(
    kernels: &[CompiledKernel],
    assets: &mut BTreeMap<String, Vec<u8>>,
) {
    for k in kernels {
        for t in &k.targets {
            assets.insert(t.asset_path.clone(), t.bytes.clone());
        }
    }
}

fn emit_wrapper_js(ir: &KernelIR, targets: &[CompiledTarget], exported: bool) -> String {
    let b64 = base64::engine::general_purpose::STANDARD;
    let variants_js: Vec<String> = targets
        .iter()
        .map(|t| {
            format!(
                "[{:?},{},{},{:?}]",
                t.target.slug(),
                t.target.width(),
                t.target.relaxed(),
                b64.encode(&t.bytes)
            )
        })
        .collect();
    let params_sig: Vec<&str> = ir.params.iter().map(|p| p.name.as_str()).collect();
    let export_kw = if exported { "export " } else { "" };
    let var_name = format!("__exactGpuVariants_{}", ir.name);

    let mut body = String::new();
    body.push_str(&format!(
        "const {var_name} = [{}];\n",
        variants_js.join(",")
    ));
    body.push_str(&format!(
        "{export_kw}function {}({}) {{\n",
        ir.name,
        params_sig.join(", ")
    ));
    body.push_str(&format!(
        "  const __k = __exactGpuSelect({:?}, {var_name});\n",
        ir.name
    ));

    let uses_mem = ir.params.iter().any(|p| p.kind == ParamKind::F32Buf);
    if !uses_mem {
        let call_args: Vec<String> = ir
            .params
            .iter()
            .map(|p| match p.kind {
                ParamKind::I32 => format!("({} | 0)", p.name),
                ParamKind::F32 => format!("Math.fround({})", p.name),
                ParamKind::F32Buf => unreachable!(),
            })
            .collect();
        body.push_str(&format!("  return __k.fn({});\n}}\n", call_args.join(", ")));
        return body;
    }

    // Reusable scratch slab starting after any persistent resident allocations
    body.push_str("  let __sp = (__exactGpuState.slabOffset + 15) & ~15;\n");
    body.push_str("  __exactGpuState.slabReuses++;\n");
    let mut call_args = Vec::new();
    let mut writebacks = Vec::new();
    for (idx, p) in ir.params.iter().enumerate() {
        match p.kind {
            ParamKind::F32Buf => {
                let ptr = format!("__p{idx}");
                let res = format!("__r{idx}");
                body.push_str(&format!(
                    "  const {res} = {name}.__exactMem === __exactGpuState.mem && {name}.buffer === __exactGpuState.mem.buffer;\n",
                    name = p.name
                ));
                body.push_str(&format!("  let {ptr} = 0;\n"));
                body.push_str(&format!("  if ({res}) {{ {ptr} = {name}.__exactPtr; }} else {{\n", name = p.name));
                body.push_str(&format!(
                    "    {ptr} = __sp; const __bl{idx} = {name}.byteLength; __exactGpuEnsure({ptr} + __bl{idx});\n",
                    name = p.name
                ));
                if !p.written {
                    body.push_str(&format!(
                        "    new Float32Array(__exactGpuState.mem.buffer, {ptr}, {name}.length).set({name});\n",
                        name = p.name
                    ));
                }
                body.push_str(&format!("    __sp = ({ptr} + __bl{idx} + 15) & ~15;\n  }}\n"));
                call_args.push(ptr.clone());
                if p.written {
                    writebacks.push(format!(
                        "  if (!{res}) {name}.set(new Float32Array(__exactGpuState.mem.buffer, {ptr}, {name}.length));\n",
                        name = p.name
                    ));
                }
            }
            ParamKind::I32 => call_args.push(format!("({} | 0)", p.name)),
            ParamKind::F32 => call_args.push(format!("Math.fround({})", p.name)),
        }
    }
    body.push_str(&format!(
        "  const __ret = __k.fn({});\n",
        call_args.join(", ")
    ));
    for wb in writebacks {
        body.push_str(&wb);
    }
    body.push_str("  return __ret;\n}\n");
    body
}

// ============================================================================
// Frontend: oxc AST -> KernelIR
// ============================================================================

fn lower_function(func: &ast::Function<'_>) -> Result<KernelIR, String> {
    let name = func
        .id
        .as_ref()
        .map(|id| id.name.as_str().to_owned())
        .ok_or("a \"use gpu\" / \"use wasm\" function must be named")?;
    let body = func
        .body
        .as_ref()
        .ok_or_else(|| format!("{name}: missing function body"))?;

    let mut params = Vec::new();
    let mut param_map = HashMap::new();
    for (idx, param) in func.params.items.iter().enumerate() {
        let ast::BindingPattern::BindingIdentifier(id) = &param.pattern else {
            return Err(format!("{name}: destructured parameters are not supported in \"use gpu\""));
        };
        let pname = id.name.as_str().to_owned();
        let kind = classify_param_type(param.type_annotation.as_deref())?;
        param_map.insert(pname.clone(), idx);
        params.push(ParamSpec {
            name: pname,
            kind,
            written: false,
        });
    }

    let mut accs: Vec<AccSpec> = Vec::new();
    let mut acc_map: HashMap<String, usize> = HashMap::new();
    let mut loop_node: Option<&ast::ForStatement<'_>> = None;
    let mut return_stmt: Option<&ast::ReturnStatement<'_>> = None;

    for stmt in &body.statements {
        match stmt {
            ast::Statement::ExpressionStatement(es) => {
                if let ast::Expression::StringLiteral(s) = &es.expression {
                    let v = s.value.as_str();
                    if matches!(v, Some("use gpu" | "use wasm")) {
                        continue;
                    }
                }
                return Err(format!("{name}: unsupported top-level statement in \"use gpu\" kernel"));
            }
            ast::Statement::VariableDeclaration(vd) => {
                for decl in &vd.declarations {
                    let ast::BindingPattern::BindingIdentifier(id) = &decl.id else {
                        return Err(format!("{name}: destructuring not supported in \"use gpu\""));
                    };
                    let init_val = match &decl.init {
                        Some(e) => eval_const_f32(e)?,
                        None => 0.0,
                    };
                    let idx = accs.len();
                    acc_map.insert(id.name.as_str().to_owned(), idx);
                    accs.push(AccSpec {
                        init: init_val,
                    });
                }
            }
            ast::Statement::ForStatement(fs) => {
                if loop_node.is_some() {
                    return Err(format!("{name}: only one top-level loop is currently supported in \"use gpu\""));
                }
                loop_node = Some(fs);
            }
            ast::Statement::ReturnStatement(rs) => {
                return_stmt = Some(rs);
            }
            _ => {
                return Err(format!("{name}: unsupported statement in \"use gpu\" kernel"));
            }
        }
    }

    let fs = loop_node.ok_or_else(|| format!("{name}: \"use gpu\" kernel requires a counted for-loop"))?;
    let (iter_name, count_param) = parse_for_header(fs, &param_map, &name)?;
    params[count_param].kind = ParamKind::I32;

    let mut local_map: HashMap<String, usize> = HashMap::new();
    let mut loop_stmts = Vec::new();
    let loop_body_stmts: &[ast::Statement<'_>] = match &fs.body {
        ast::Statement::BlockStatement(b) => &b.body,
        other => std::slice::from_ref(other),
    };

    for st in loop_body_stmts {
        match st {
            ast::Statement::VariableDeclaration(vd) => {
                for decl in &vd.declarations {
                    let ast::BindingPattern::BindingIdentifier(id) = &decl.id else {
                        return Err(format!("{name}: destructuring not supported in loop"));
                    };
                    let init = decl
                        .init
                        .as_ref()
                        .ok_or_else(|| format!("{name}: loop variable needs initializer"))?;
                    let expr = lower_expr(init, &param_map, &local_map, &iter_name, &name)?;
                    let local_idx = local_map.len();
                    local_map.insert(id.name.as_str().to_owned(), local_idx);
                    loop_stmts.push(LoopStmt::Let { local_idx, expr });
                }
            }
            ast::Statement::ExpressionStatement(es) => {
                let ast::Expression::AssignmentExpression(assign) = &es.expression else {
                    return Err(format!("{name}: expected assignment inside \"use gpu\" loop"));
                };
                match &assign.left {
                    ast::AssignmentTarget::ComputedMemberExpression(cme) => {
                        if assign.operator != ast::AssignmentOperator::Assign {
                            return Err(format!("{name}: only plain `=` store supported on buffer"));
                        }
                        let ast::Expression::Identifier(obj) = cme.object.get_inner_expression() else {
                            return Err(format!("{name}: store target must be a buffer parameter"));
                        };
                        let ast::Expression::Identifier(idx_id) = cme.expression.get_inner_expression() else {
                            return Err(format!("{name}: store index must be `{iter_name}`"));
                        };
                        if idx_id.name.as_str() != iter_name {
                            return Err(format!("{name}: store index must be `{iter_name}`"));
                        }
                        let &buf_param = param_map
                            .get(obj.name.as_str())
                            .ok_or_else(|| format!("{name}: unknown buffer `{}`", obj.name))?;
                        if params[buf_param].kind != ParamKind::F32Buf {
                            return Err(format!("{name}: `{}` is not a Float32Array parameter", obj.name));
                        }
                        params[buf_param].written = true;
                        let expr = lower_expr(&assign.right, &param_map, &local_map, &iter_name, &name)?;
                        loop_stmts.push(LoopStmt::Store { buf_param, expr });
                    }
                    ast::AssignmentTarget::AssignmentTargetIdentifier(id) => {
                        let acc_name = id.name.as_str();
                        let &acc_idx = acc_map
                            .get(acc_name)
                            .ok_or_else(|| format!("{name}: unknown accumulator `{acc_name}`"))?;
                        match assign.operator {
                            ast::AssignmentOperator::Addition => {
                                let expr = lower_expr(&assign.right, &param_map, &local_map, &iter_name, &name)?;
                                loop_stmts.push(LoopStmt::Accum { acc_idx, op: BinOp::Add, expr });
                            }
                            ast::AssignmentOperator::Subtraction => {
                                let expr = lower_expr(&assign.right, &param_map, &local_map, &iter_name, &name)?;
                                loop_stmts.push(LoopStmt::Accum { acc_idx, op: BinOp::Sub, expr });
                            }
                            ast::AssignmentOperator::Assign => {
                                // Support `acc = acc + expr` or `acc = acc - expr`
                                let ast::Expression::BinaryExpression(bin) = assign.right.get_inner_expression() else {
                                    return Err(format!("{name}: accumulator update must be `acc = acc + expr`"));
                                };
                                let ast::Expression::Identifier(lhs_id) = bin.left.get_inner_expression() else {
                                    return Err(format!("{name}: accumulator LHS must be `{acc_name}`"));
                                };
                                if lhs_id.name.as_str() != acc_name {
                                    return Err(format!("{name}: accumulator LHS must be `{acc_name}`"));
                                }
                                let op = match bin.operator {
                                    ast::BinaryOperator::Addition => BinOp::Add,
                                    ast::BinaryOperator::Subtraction => BinOp::Sub,
                                    _ => return Err(format!("{name}: accumulator only supports + or -")),
                                };
                                let expr = lower_expr(&bin.right, &param_map, &local_map, &iter_name, &name)?;
                                loop_stmts.push(LoopStmt::Accum { acc_idx, op, expr });
                            }
                            _ => return Err(format!("{name}: unsupported accumulator operator")),
                        }
                    }
                    _ => return Err(format!("{name}: unsupported assignment target in loop")),
                }
            }
            _ => return Err(format!("{name}: unsupported statement inside \"use gpu\" loop")),
        }
    }

    let return_kind = match return_stmt.and_then(|r| r.argument.as_ref()) {
        Some(expr) => match expr.get_inner_expression() {
            ast::Expression::Identifier(id) => {
                if let Some(&a) = acc_map.get(id.name.as_str()) {
                    ReturnKind::Acc(a)
                } else if let Some(&p) = param_map.get(id.name.as_str()) {
                    ReturnKind::Param(p)
                } else {
                    return Err(format!("{name}: unknown return identifier `{}`", id.name));
                }
            }
            other => ReturnKind::Lit(eval_const_f32(other)?),
        },
        None => ReturnKind::Lit(0.0),
    };

    Ok(KernelIR {
        name,
        params,
        count_param,
        accs,
        loop_locals: local_map.len(),
        loop_stmts,
        return_kind,
    })
}

fn classify_param_type(ann: Option<&ast::TSTypeAnnotation<'_>>) -> Result<ParamKind, String> {
    let Some(ann) = ann else {
        return Ok(ParamKind::F32);
    };
    match &ann.type_annotation {
        ast::TSType::TSNumberKeyword(_) => Ok(ParamKind::F32),
        ast::TSType::TSTypeReference(tr) => {
            let ast::TSTypeName::IdentifierReference(id) = &tr.type_name else {
                return Err("unsupported qualified parameter type in \"use gpu\"".into());
            };
            match id.name.as_str() {
                "Float32Array" => Ok(ParamKind::F32Buf),
                "f32" => Ok(ParamKind::F32),
                "i32" | "u32" => Ok(ParamKind::I32),
                other => Err(format!("unsupported parameter type `{other}` in \"use gpu\"")),
            }
        }
        _ => Err("unsupported parameter type in \"use gpu\"".into()),
    }
}

fn eval_const_f32(expr: &ast::Expression<'_>) -> Result<f32, String> {
    match expr.get_inner_expression() {
        ast::Expression::NumericLiteral(n) => Ok(n.value as f32),
        ast::Expression::UnaryExpression(u) if u.operator == ast::UnaryOperator::UnaryNegation => {
            Ok(-eval_const_f32(&u.argument)?)
        }
        _ => Err("expected numeric constant".into()),
    }
}

fn parse_for_header(
    fs: &ast::ForStatement<'_>,
    param_map: &HashMap<String, usize>,
    fn_name: &str,
) -> Result<(String, usize), String> {
    let Some(ast::ForStatementInit::VariableDeclaration(init)) = &fs.init else {
        return Err(format!("{fn_name}: for-loop must initialize `let i = 0`"));
    };
    let Some(decl) = init.declarations.first() else {
        return Err(format!("{fn_name}: missing loop variable"));
    };
    let ast::BindingPattern::BindingIdentifier(id) = &decl.id else {
        return Err(format!("{fn_name}: invalid loop variable"));
    };
    let iter_name = id.name.as_str().to_owned();
    let Some(ast::Expression::BinaryExpression(test)) = fs.test.as_ref().map(|e| e.get_inner_expression()) else {
        return Err(format!("{fn_name}: for-loop test must be `i < count`"));
    };
    if test.operator != ast::BinaryOperator::LessThan {
        return Err(format!("{fn_name}: for-loop test must use `<`"));
    }
    let ast::Expression::Identifier(bound_id) = test.right.get_inner_expression() else {
        return Err(format!("{fn_name}: for-loop bound must be a parameter"));
    };
    let &count_param = param_map
        .get(bound_id.name.as_str())
        .ok_or_else(|| format!("{fn_name}: unknown loop bound `{}`", bound_id.name))?;
    Ok((iter_name, count_param))
}

fn lower_expr(
    expr: &ast::Expression<'_>,
    param_map: &HashMap<String, usize>,
    local_map: &HashMap<String, usize>,
    iter_name: &str,
    fn_name: &str,
) -> Result<Expr, String> {
    match expr.get_inner_expression() {
        ast::Expression::NumericLiteral(n) => Ok(Expr::Lit(n.value as f32)),
        ast::Expression::Identifier(id) => {
            let name = id.name.as_str();
            if name == iter_name {
                Ok(Expr::IterVar)
            } else if let Some(&l) = local_map.get(name) {
                Ok(Expr::Local(l))
            } else if let Some(&p) = param_map.get(name) {
                Ok(Expr::Param(p))
            } else {
                Err(format!("{fn_name}: unknown identifier `{name}` in \"use gpu\" loop"))
            }
        }
        ast::Expression::UnaryExpression(u) if u.operator == ast::UnaryOperator::UnaryNegation => {
            Ok(Expr::Neg(Box::new(lower_expr(
                &u.argument,
                param_map,
                local_map,
                iter_name,
                fn_name,
            )?)))
        }
        ast::Expression::BinaryExpression(b) => {
            let op = match b.operator {
                ast::BinaryOperator::Addition => BinOp::Add,
                ast::BinaryOperator::Subtraction => BinOp::Sub,
                ast::BinaryOperator::Multiplication => BinOp::Mul,
                ast::BinaryOperator::Division => BinOp::Div,
                _ => return Err(format!("{fn_name}: unsupported binary operator in \"use gpu\"")),
            };
            let lhs = lower_expr(&b.left, param_map, local_map, iter_name, fn_name)?;
            let rhs = lower_expr(&b.right, param_map, local_map, iter_name, fn_name)?;
            Ok(Expr::Bin {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        ast::Expression::ComputedMemberExpression(cme) => {
            let ast::Expression::Identifier(obj) = cme.object.get_inner_expression() else {
                return Err(format!("{fn_name}: buffer load target must be a parameter"));
            };
            let ast::Expression::Identifier(idx_id) = cme.expression.get_inner_expression() else {
                return Err(format!("{fn_name}: buffer load index must be `{iter_name}`"));
            };
            if idx_id.name.as_str() != iter_name {
                return Err(format!("{fn_name}: buffer load index must be `{iter_name}`"));
            }
            let &buf_param = param_map
                .get(obj.name.as_str())
                .ok_or_else(|| format!("{fn_name}: unknown buffer `{}`", obj.name))?;
            Ok(Expr::Load { buf_param })
        }
        ast::Expression::CallExpression(call) => {
            let ast::Expression::StaticMemberExpression(sme) = call.callee.get_inner_expression() else {
                return Err(format!("{fn_name}: only Math.* calls are supported in \"use gpu\""));
            };
            let ast::Expression::Identifier(obj) = sme.object.get_inner_expression() else {
                return Err(format!("{fn_name}: only Math.* calls are supported in \"use gpu\""));
            };
            if obj.name.as_str() != "Math" {
                return Err(format!("{fn_name}: only Math.* calls are supported in \"use gpu\""));
            }
            let fn_id = match sme.property.name.as_str() {
                "abs" => MathFn::Abs,
                "sqrt" => MathFn::Sqrt,
                "min" => MathFn::Min,
                "max" => MathFn::Max,
                "sin" => MathFn::Sin,
                "cos" => MathFn::Cos,
                "fround" => MathFn::Fround,
                other => return Err(format!("{fn_name}: unsupported Math.{other} in \"use gpu\"")),
            };
            let mut args = Vec::with_capacity(call.arguments.len());
            for a in &call.arguments {
                let Some(ae) = a.as_expression() else {
                    return Err(format!("{fn_name}: spread arguments not supported"));
                };
                args.push(lower_expr(ae, param_map, local_map, iter_name, fn_name)?);
            }
            Ok(Expr::Call { fn_id, args })
        }
        _ => Err(format!("{fn_name}: unsupported expression in \"use gpu\" loop")),
    }
}

// ============================================================================
// Backend: Pure-Rust Multi-Target Wasm Binary Emitter (Scalar -> 16-wide FMA)
// ============================================================================

const VAL_I32: u8 = 0x7f;
const VAL_F32: u8 = 0x7d;
const VAL_V128: u8 = 0x7b;

fn push_uleb(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn push_sleb(out: &mut Vec<u8>, mut v: i32) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0);
        out.push(if done { b } else { b | 0x80 });
        if done {
            break;
        }
    }
}

fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_uleb(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

fn push_f32_const(code: &mut Vec<u8>, v: f32) {
    code.push(0x43);
    code.extend_from_slice(&v.to_le_bytes());
}

fn push_v128_splat_f32(code: &mut Vec<u8>, v: f32) {
    code.push(0xfd);
    code.push(0x0c);
    let b = v.to_le_bytes();
    for _ in 0..4 {
        code.extend_from_slice(&b);
    }
}

fn push_v128_i32x4(code: &mut Vec<u8>, lanes: [i32; 4]) {
    code.push(0xfd);
    code.push(0x0c);
    for x in lanes {
        code.extend_from_slice(&x.to_le_bytes());
    }
}

fn push_local_get(code: &mut Vec<u8>, idx: u32) {
    code.push(0x20);
    push_uleb(code, idx);
}

fn push_local_set(code: &mut Vec<u8>, idx: u32) {
    code.push(0x21);
    push_uleb(code, idx);
}

fn push_local_tee(code: &mut Vec<u8>, idx: u32) {
    code.push(0x22);
    push_uleb(code, idx);
}

fn push_vop(code: &mut Vec<u8>, subop: u32) {
    code.push(0xfd);
    push_uleb(code, subop);
}

fn emit_wasm(ir: &KernelIR, target: TargetId) -> Result<Vec<u8>, String> {
    let uses_mem = ir.params.iter().any(|p| p.kind == ParamKind::F32Buf);
    let param_types: Vec<u8> = ir
        .params
        .iter()
        .map(|p| match p.kind {
            ParamKind::F32Buf | ParamKind::I32 => VAL_I32,
            ParamKind::F32 => VAL_F32,
        })
        .collect();
    let ret_type = match ir.return_kind {
        ReturnKind::Param(p) if ir.params[p].kind == ParamKind::I32 => VAL_I32,
        _ => VAL_F32,
    };

    // Local index layout:
    // 0..P: params
    // P: iter_i (i32)
    // P+1: limit (i32)
    // P+2: byte_off (i32)
    // Next: scalar_accs (f32) x accs.len()
    // Next: scalar_locals (f32) x loop_locals
    // Next: scalar_tmp0, scalar_tmp1 (f32) (for inline sin/cos)
    // If SIMD:
    //   vec_accs (v128) x (accs.len() * unroll)
    //   vec_locals (v128) x loop_locals
    //   vec_tmp0, vec_tmp1 (v128) (for inline fast SIMD sin/cos)
    let p_count = ir.params.len() as u32;
    let i_loc = p_count;
    let lim_loc = p_count + 1;
    let off_loc = p_count + 2;
    let s_acc_base = p_count + 3;
    let s_loc_base = s_acc_base + ir.accs.len() as u32;
    let s_tmp0 = s_loc_base + ir.loop_locals as u32;
    let s_tmp1 = s_tmp0 + 1;
    let f32_locals_count = (ir.accs.len() + ir.loop_locals + 2) as u32;

    let unroll = target.unroll() as u32;
    let v_acc_base = s_tmp1 + 1;
    let v_loc_base = v_acc_base + (ir.accs.len() as u32 * unroll);
    let v_tmp0 = v_loc_base + ir.loop_locals as u32;
    let v_tmp1 = v_tmp0 + 1;
    let v128_locals_count = if target.simd() {
        (ir.accs.len() as u32 * unroll) + ir.loop_locals as u32 + 2
    } else {
        0
    };

    let mut body = Vec::with_capacity(2048);
    // Local declarations
    let mut groups: Vec<(u32, u8)> = vec![(3, VAL_I32)];
    if f32_locals_count > 0 {
        groups.push((f32_locals_count, VAL_F32));
    }
    if v128_locals_count > 0 {
        groups.push((v128_locals_count, VAL_V128));
    }
    push_uleb(&mut body, groups.len() as u32);
    for (cnt, ty) in groups {
        push_uleb(&mut body, cnt);
        body.push(ty);
    }

    // Initialize scalar accumulators
    for (idx, acc) in ir.accs.iter().enumerate() {
        push_f32_const(&mut body, acc.init);
        push_local_set(&mut body, s_acc_base + idx as u32);
    }
    // Initialize i = 0
    body.push(0x41);
    push_sleb(&mut body, 0);
    push_local_set(&mut body, i_loc);

    if target.simd() {
        // Initialize vector accumulators to 0
        for u in 0..unroll {
            for a in 0..ir.accs.len() as u32 {
                push_v128_splat_f32(&mut body, 0.0);
                push_local_set(&mut body, v_acc_base + a * unroll + u);
            }
        }

        // Unrolled SIMD loop: step = 4 * unroll
        let step = 4 * unroll;
        // lim = count & !(step - 1)  (when count > 0)
        push_local_get(&mut body, ir.count_param as u32);
        body.push(0x41);
        push_sleb(&mut body, !(step as i32 - 1));
        body.push(0x71); // i32.and
        push_local_set(&mut body, lim_loc);

        // block $vbreak { loop $vloop { br_if $vbreak (i >= lim); ... i += step; br $vloop; } }
        body.push(0x02); body.push(0x40); // block
        body.push(0x03); body.push(0x40); // loop
        push_local_get(&mut body, i_loc);
        push_local_get(&mut body, lim_loc);
        body.push(0x4e); // i32.ge_s
        body.push(0x0d); push_uleb(&mut body, 1); // br_if 1

        for u in 0..unroll {
            let lane_off = (u * 4) as i32;
            emit_simd_slice(
                &mut body,
                ir,
                target,
                i_loc,
                off_loc,
                lane_off,
                u,
                unroll,
                v_acc_base,
                v_loc_base,
                v_tmp0,
                v_tmp1,
            );
        }

        push_local_get(&mut body, i_loc);
        body.push(0x41); push_sleb(&mut body, step as i32);
        body.push(0x6a); // i32.add
        push_local_set(&mut body, i_loc);
        body.push(0x0c); push_uleb(&mut body, 0); // br 0
        body.push(0x0b); // end loop
        body.push(0x0b); // end block

        // If unroll > 1, also emit a 4-wide SIMD cleanup loop
        if unroll > 1 {
            push_local_get(&mut body, ir.count_param as u32);
            body.push(0x41); push_sleb(&mut body, !3i32);
            body.push(0x71);
            push_local_set(&mut body, lim_loc);

            body.push(0x02); body.push(0x40);
            body.push(0x03); body.push(0x40);
            push_local_get(&mut body, i_loc);
            push_local_get(&mut body, lim_loc);
            body.push(0x4e);
            body.push(0x0d); push_uleb(&mut body, 1);

            emit_simd_slice(
                &mut body,
                ir,
                target,
                i_loc,
                off_loc,
                0,
                0,
                unroll,
                v_acc_base,
                v_loc_base,
                v_tmp0,
                v_tmp1,
            );

            push_local_get(&mut body, i_loc);
            body.push(0x41); push_sleb(&mut body, 4);
            body.push(0x6a);
            push_local_set(&mut body, i_loc);
            body.push(0x0c); push_uleb(&mut body, 0);
            body.push(0x0b);
            body.push(0x0b);
        }

        // Horizontally reduce vector accumulators into scalar accumulators
        for a in 0..ir.accs.len() as u32 {
            push_local_get(&mut body, v_acc_base + a * unroll);
            for u in 1..unroll {
                push_local_get(&mut body, v_acc_base + a * unroll + u);
                push_vop(&mut body, 0xe4); // f32x4.add
            }
            push_local_set(&mut body, v_tmp0);
            push_local_get(&mut body, s_acc_base + a);
            for lane in 0..4u8 {
                push_local_get(&mut body, v_tmp0);
                body.push(0xfd); body.push(0x1f); body.push(lane); // f32x4.extract_lane
                body.push(0x92); // f32.add
            }
            push_local_set(&mut body, s_acc_base + a);
        }
    }

    // Scalar loop (handles full loop for ScalarU1, or remaining < 4 tail for SIMD)
    body.push(0x02); body.push(0x40);
    body.push(0x03); body.push(0x40);
    push_local_get(&mut body, i_loc);
    push_local_get(&mut body, ir.count_param as u32);
    body.push(0x4e); // i32.ge_s
    body.push(0x0d); push_uleb(&mut body, 1);

    if uses_mem {
        push_local_get(&mut body, i_loc);
        body.push(0x41); push_sleb(&mut body, 2);
        body.push(0x74); // i32.shl (i * 4)
        push_local_set(&mut body, off_loc);
    }

    for st in &ir.loop_stmts {
        match st {
            LoopStmt::Let { local_idx, expr } => {
                emit_scalar_expr(&mut body, expr, ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
                push_local_set(&mut body, s_loc_base + *local_idx as u32);
            }
            LoopStmt::Store { buf_param, expr } => {
                push_local_get(&mut body, *buf_param as u32);
                push_local_get(&mut body, off_loc);
                body.push(0x6a); // i32.add
                emit_scalar_expr(&mut body, expr, ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
                body.push(0x38); body.push(0x02); body.push(0x00); // f32.store align=2 offset=0
            }
            LoopStmt::Accum { acc_idx, op, expr } => {
                push_local_get(&mut body, s_acc_base + *acc_idx as u32);
                emit_scalar_expr(&mut body, expr, ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
                body.push(match op {
                    BinOp::Add => 0x92,
                    BinOp::Sub => 0x93,
                    _ => 0x92,
                });
                push_local_set(&mut body, s_acc_base + *acc_idx as u32);
            }
        }
    }

    push_local_get(&mut body, i_loc);
    body.push(0x41); push_sleb(&mut body, 1);
    body.push(0x6a);
    push_local_set(&mut body, i_loc);
    body.push(0x0c); push_uleb(&mut body, 0);
    body.push(0x0b);
    body.push(0x0b);

    // Return value
    match ir.return_kind {
        ReturnKind::Acc(a) => push_local_get(&mut body, s_acc_base + a as u32),
        ReturnKind::Param(p) => push_local_get(&mut body, p as u32),
        ReturnKind::Lit(v) => push_f32_const(&mut body, v),
    }
    body.push(0x0b); // end function

    // Assemble Wasm module
    let mut wasm = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

    // Section 1: Type
    let mut sec = Vec::new();
    push_uleb(&mut sec, 1);
    sec.push(0x60);
    push_uleb(&mut sec, param_types.len() as u32);
    sec.extend_from_slice(&param_types);
    push_uleb(&mut sec, 1);
    sec.push(ret_type);
    push_section(&mut wasm, 1, &sec);

    // Section 2: Import (memory if needed)
    if uses_mem {
        let mut imp = Vec::new();
        push_uleb(&mut imp, 1);
        push_uleb(&mut imp, 3); imp.extend_from_slice(b"env");
        push_uleb(&mut imp, 6); imp.extend_from_slice(b"memory");
        imp.push(0x02); // memory
        imp.push(0x00); // min only
        push_uleb(&mut imp, 1);
        push_section(&mut wasm, 2, &imp);
    }

    // Section 3: Function
    push_section(&mut wasm, 3, &[0x01, 0x00]);

    // Section 7: Export
    let mut exp = Vec::new();
    push_uleb(&mut exp, 1);
    push_uleb(&mut exp, ir.name.len() as u32);
    exp.extend_from_slice(ir.name.as_bytes());
    exp.push(0x00); // func
    push_uleb(&mut exp, 0);
    push_section(&mut wasm, 7, &exp);

    // Section 10: Code
    let mut code = Vec::new();
    push_uleb(&mut code, 1);
    push_uleb(&mut code, body.len() as u32);
    code.extend_from_slice(&body);
    push_section(&mut wasm, 10, &code);

    Ok(wasm)
}

#[allow(clippy::too_many_arguments)]
fn emit_simd_slice(
    code: &mut Vec<u8>,
    ir: &KernelIR,
    target: TargetId,
    i_loc: u32,
    off_loc: u32,
    lane_off: i32,
    u_idx: u32,
    unroll: u32,
    v_acc_base: u32,
    v_loc_base: u32,
    v_tmp0: u32,
    v_tmp1: u32,
) {
    let uses_mem = ir.params.iter().any(|p| p.kind == ParamKind::F32Buf);
    if uses_mem {
        push_local_get(code, i_loc);
        if lane_off != 0 {
            code.push(0x41); push_sleb(code, lane_off);
            code.push(0x6a);
        }
        code.push(0x41); push_sleb(code, 2);
        code.push(0x74); // shl 2
        push_local_set(code, off_loc);
    }
    for st in &ir.loop_stmts {
        match st {
            LoopStmt::Let { local_idx, expr } => {
                emit_simd_expr(code, expr, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                push_local_set(code, v_loc_base + *local_idx as u32);
            }
            LoopStmt::Store { buf_param, expr } => {
                push_local_get(code, *buf_param as u32);
                push_local_get(code, off_loc);
                code.push(0x6a);
                emit_simd_expr(code, expr, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                code.push(0xfd); code.push(0x0b); code.push(0x02); code.push(0x00); // v128.store
            }
            LoopStmt::Accum { acc_idx, op, expr } => {
                let acc_loc = v_acc_base + (*acc_idx as u32) * unroll + u_idx;
                push_local_get(code, acc_loc);
                emit_simd_expr(code, expr, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                push_vop(code, match op {
                    BinOp::Add => 0xe4, // f32x4.add
                    BinOp::Sub => 0xe5, // f32x4.sub
                    _ => 0xe4,
                });
                push_local_set(code, acc_loc);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_simd_expr(
    code: &mut Vec<u8>,
    expr: &Expr,
    ir: &KernelIR,
    target: TargetId,
    i_loc: u32,
    off_loc: u32,
    lane_off: i32,
    v_loc_base: u32,
    v_tmp0: u32,
    v_tmp1: u32,
) {
    match expr {
        Expr::Lit(v) => push_v128_splat_f32(code, *v),
        Expr::Param(p) => {
            push_local_get(code, *p as u32);
            if ir.params[*p].kind == ParamKind::I32 {
                code.push(0xb2); // f32.convert_i32_s
            }
            push_vop(code, 0x13); // f32x4.splat
        }
        Expr::IterVar => {
            push_local_get(code, i_loc);
            push_vop(code, 0x11); // i32x4.splat
            push_v128_i32x4(code, [lane_off, lane_off + 1, lane_off + 2, lane_off + 3]);
            push_vop(code, 0xae); // i32x4.add
            push_vop(code, 0xfa); // f32x4.convert_i32x4_s
        }
        Expr::Local(l) => push_local_get(code, v_loc_base + *l as u32),
        Expr::Load { buf_param } => {
            push_local_get(code, *buf_param as u32);
            push_local_get(code, off_loc);
            code.push(0x6a);
            code.push(0xfd); code.push(0x00); code.push(0x02); code.push(0x00); // v128.load
        }
        Expr::Neg(inner) => {
            emit_simd_expr(code, inner, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
            push_vop(code, 0xe1); // f32x4.neg
        }
        Expr::Bin { op, lhs, rhs } => {
            // Relaxed SIMD FMA fusion: (a * b) + c -> f32x4.relaxed_madd(a, b, c)
            if target.relaxed() {
                if *op == BinOp::Add {
                    if let Expr::Bin { op: BinOp::Mul, lhs: a, rhs: b } = lhs.as_ref() {
                        emit_simd_expr(code, a, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                        emit_simd_expr(code, b, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                        emit_simd_expr(code, rhs, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                        push_vop(code, 0x105); // f32x4.relaxed_madd
                        return;
                    }
                    if let Expr::Bin { op: BinOp::Mul, lhs: a, rhs: b } = rhs.as_ref() {
                        emit_simd_expr(code, a, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                        emit_simd_expr(code, b, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                        emit_simd_expr(code, lhs, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                        push_vop(code, 0x105); // f32x4.relaxed_madd
                        return;
                    }
                } else if *op == BinOp::Sub {
                    if let Expr::Bin { op: BinOp::Mul, lhs: a, rhs: b } = rhs.as_ref() {
                        emit_simd_expr(code, a, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                        emit_simd_expr(code, b, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                        emit_simd_expr(code, lhs, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                        push_vop(code, 0x106); // f32x4.relaxed_nmadd
                        return;
                    }
                }
            }
            emit_simd_expr(code, lhs, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
            emit_simd_expr(code, rhs, ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
            push_vop(code, match op {
                BinOp::Add => 0xe4,
                BinOp::Sub => 0xe5,
                BinOp::Mul => 0xe6,
                BinOp::Div => 0xe7,
            });
        }
        Expr::Call { fn_id, args } => match fn_id {
            MathFn::Abs => {
                emit_simd_expr(code, &args[0], ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                push_vop(code, 0xe0);
            }
            MathFn::Sqrt => {
                emit_simd_expr(code, &args[0], ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                push_vop(code, 0xe3);
            }
            MathFn::Min => {
                emit_simd_expr(code, &args[0], ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                emit_simd_expr(code, &args[1], ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                push_vop(code, 0xe8);
            }
            MathFn::Max => {
                emit_simd_expr(code, &args[0], ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                emit_simd_expr(code, &args[1], ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                push_vop(code, 0xe9);
            }
            MathFn::Fround => {
                emit_simd_expr(code, &args[0], ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
            }
            MathFn::Sin | MathFn::Cos => {
                emit_simd_expr(code, &args[0], ir, target, i_loc, off_loc, lane_off, v_loc_base, v_tmp0, v_tmp1);
                if *fn_id == MathFn::Cos {
                    push_v128_splat_f32(code, std::f32::consts::FRAC_PI_2);
                    push_vop(code, 0xe4); // x + pi/2
                }
                // Fast branchless minimax sin(x):
                // t = x * (1 / 2pi); t = t - nearest(t);
                // p = 16.0 * t * (0.5 - abs(t));
                // y = p * (0.775 + 0.225 * abs(p));
                push_v128_splat_f32(code, 1.0 / std::f32::consts::TAU);
                push_vop(code, 0xe6); // mul
                push_local_tee(code, v_tmp0);
                push_local_get(code, v_tmp0);
                push_vop(code, 0x6a); // f32x4.nearest
                push_vop(code, 0xe5); // sub -> t in [-0.5, 0.5]
                push_local_tee(code, v_tmp0);

                push_v128_splat_f32(code, 16.0);
                push_vop(code, 0xe6); // 16 * t
                push_v128_splat_f32(code, 0.5);
                push_local_get(code, v_tmp0);
                push_vop(code, 0xe0); // abs(t)
                push_vop(code, 0xe5); // 0.5 - abs(t)
                push_vop(code, 0xe6); // p = 16 * t * (0.5 - abs(t))
                push_local_tee(code, v_tmp1);

                push_local_get(code, v_tmp1);
                push_vop(code, 0xe0); // abs(p)
                push_v128_splat_f32(code, 0.225);
                if target.relaxed() {
                    push_v128_splat_f32(code, 0.775);
                    push_vop(code, 0x105); // 0.225 * abs(p) + 0.775
                } else {
                    push_vop(code, 0xe6);
                    push_v128_splat_f32(code, 0.775);
                    push_vop(code, 0xe4);
                }
                push_vop(code, 0xe6); // p * (0.775 + 0.225 * abs(p))
            }
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_scalar_expr(
    code: &mut Vec<u8>,
    expr: &Expr,
    ir: &KernelIR,
    i_loc: u32,
    off_loc: u32,
    s_loc_base: u32,
    s_tmp0: u32,
    s_tmp1: u32,
) {
    match expr {
        Expr::Lit(v) => push_f32_const(code, *v),
        Expr::Param(p) => {
            push_local_get(code, *p as u32);
            if ir.params[*p].kind == ParamKind::I32 {
                code.push(0xb2); // f32.convert_i32_s
            }
        }
        Expr::IterVar => {
            push_local_get(code, i_loc);
            code.push(0xb2);
        }
        Expr::Local(l) => push_local_get(code, s_loc_base + *l as u32),
        Expr::Load { buf_param } => {
            push_local_get(code, *buf_param as u32);
            push_local_get(code, off_loc);
            code.push(0x6a);
            code.push(0x2a); code.push(0x02); code.push(0x00); // f32.load
        }
        Expr::Neg(inner) => {
            emit_scalar_expr(code, inner, ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
            code.push(0x8c); // f32.neg
        }
        Expr::Bin { op, lhs, rhs } => {
            emit_scalar_expr(code, lhs, ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
            emit_scalar_expr(code, rhs, ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
            code.push(match op {
                BinOp::Add => 0x92,
                BinOp::Sub => 0x93,
                BinOp::Mul => 0x94,
                BinOp::Div => 0x95,
            });
        }
        Expr::Call { fn_id, args } => match fn_id {
            MathFn::Abs => {
                emit_scalar_expr(code, &args[0], ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
                code.push(0x8b);
            }
            MathFn::Sqrt => {
                emit_scalar_expr(code, &args[0], ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
                code.push(0x91);
            }
            MathFn::Min => {
                emit_scalar_expr(code, &args[0], ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
                emit_scalar_expr(code, &args[1], ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
                code.push(0x96);
            }
            MathFn::Max => {
                emit_scalar_expr(code, &args[0], ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
                emit_scalar_expr(code, &args[1], ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
                code.push(0x97);
            }
            MathFn::Fround => {
                emit_scalar_expr(code, &args[0], ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
            }
            MathFn::Sin | MathFn::Cos => {
                emit_scalar_expr(code, &args[0], ir, i_loc, off_loc, s_loc_base, s_tmp0, s_tmp1);
                if *fn_id == MathFn::Cos {
                    push_f32_const(code, std::f32::consts::FRAC_PI_2);
                    code.push(0x92);
                }
                push_f32_const(code, 1.0 / std::f32::consts::TAU);
                code.push(0x94);
                push_local_tee(code, s_tmp0);
                push_local_get(code, s_tmp0);
                code.push(0x90); // f32.nearest
                code.push(0x93); // sub
                push_local_tee(code, s_tmp0);

                push_f32_const(code, 16.0);
                code.push(0x94);
                push_f32_const(code, 0.5);
                push_local_get(code, s_tmp0);
                code.push(0x8b); // abs
                code.push(0x93);
                code.push(0x94);
                push_local_tee(code, s_tmp1);

                push_local_get(code, s_tmp1);
                code.push(0x8b);
                push_f32_const(code, 0.225);
                code.push(0x94);
                push_f32_const(code, 0.775);
                code.push(0x92);
                code.push(0x94);
            }
        },
    }
}

fn validate_wasm(bytes: &[u8], target: TargetId) -> Result<(), String> {
    let mut validator = Validator::new();
    validator
        .validate_all(bytes)
        .map_err(|e| format!("invalid Wasm for {}: {e}", target.slug()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxc_span::SourceType;

    fn compile_src(src: &str) -> CompiledKernel {
        let alloc = oxc_allocator::Allocator::default();
        let parsed = oxc_parser::Parser::new(&alloc, src, SourceType::ts()).parse();
        assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        for stmt in &parsed.program.body {
            if let ast::Statement::ExportDeclaration(ed) = stmt {
                if let ast::Declaration::FunctionDeclaration(f) = &ed.declaration {
                    assert!(has_gpu_directive(f));
                    return compile_function(f, true).expect("compile_function");
                }
            }
        }
        panic!("no exported function found");
    }

    #[test]
    fn compiles_7_validated_wasm_targets_for_buffer_kernel() {
        let src = r#"
export function scoreBatch(
  price: Float32Array,
  qty: Float32Array,
  beta: Float32Array,
  out: Float32Array,
  shock: number,
  count: number
): number {
  "use gpu";
  let total = 0;
  for (let i = 0; i < count; i++) {
    const p = price[i];
    const q = qty[i];
    const b = beta[i];
    const adj = p * shock + b * 1.25;
    const r = adj * q + Math.sin(b) * p;
    const h = r * 0.92 + Math.cos(b) * q;
    out[i] = h;
    total = total + h;
  }
  return total;
}
"#;
        let k = compile_src(src);
        assert_eq!(k.name, "scoreBatch");
        assert_eq!(k.targets.len(), 7);
        assert!(k.uses_memory);
        assert!(k.wrapper_js.contains("__exactGpuSelect"));
        assert!(k.wrapper_js.contains("relaxed-fma-u4"));
        assert!(k.wrapper_js.contains("scalar-u1"));
    }

    #[test]
    fn compiles_7_validated_wasm_targets_for_scalar_contract_kernel() {
        let src = r#"
export function scoreSeries(count: number, shock: number): number {
  "use wasm";
  let acc = 0;
  for (let i = 0; i < count; i++) {
    const x = i * 0.001 + shock;
    const v = Math.sin(x) * shock + Math.cos(x) * 1.25;
    acc = acc + v * 0.5;
  }
  return acc;
}
"#;
        let k = compile_src(src);
        assert_eq!(k.name, "scoreSeries");
        assert_eq!(k.targets.len(), 7);
        assert!(!k.uses_memory);
    }

    #[test]
    fn emits_exact_static_web_esm_and_gpu_assets_for_gpu_bench() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("apps/gpu-bench")
            .canonicalize()
            .unwrap();
        let app = root.join("app.ts");
        let bytes = std::fs::read(&app).unwrap();
        let plan = contract::compile_path(&root.join("app.contract")).unwrap();
        let (_, m) = crate::app_data::esm::prepare(
            &root,
            &app,
            bytes,
            &[
                "scoreSeries".into(),
                "scoreSeriesJs".into(),
                "scoreBatch".into(),
                "scoreBatchJs".into(),
                "fmaBatch".into(),
                "fmaBatchJs".into(),
            ],
            &plan,
            &mut |p| p.canonicalize(),
            None,
        )
        .expect("prepare apps/gpu-bench");
        assert!(m.uses_wasm, "AppModule must set uses_wasm = true");

        if let Ok(out_dir) = std::env::var("EXACT_GPU_BENCH_OUT") {
            let out = std::path::PathBuf::from(out_dir);
            let _ = std::fs::remove_dir_all(&out);
            std::fs::create_dir_all(&out).unwrap();
            let mut plan_mut = crate::plan::Plan::new(&plan);
            let mut assets = BTreeMap::new();
            let entry_path = m.asset_path.clone();
            m.attach(&mut plan_mut, &mut assets);
            let wasm_count = assets.keys().filter(|k| k.ends_with(".wasm")).count();
            assert_eq!(wasm_count, 21, "3 kernels x 7 targets = 21 .wasm assets");
            for (rel, data) in &assets {
                let full = out.join(rel);
                if let Some(parent) = full.parent() {
                    std::fs::create_dir_all(parent).unwrap();
                }
                std::fs::write(&full, data).unwrap();
            }
            std::fs::write(out.join("entry.txt"), &entry_path).unwrap();
        }
    }
}

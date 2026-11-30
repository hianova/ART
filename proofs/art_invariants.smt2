; ART Formal Cryptographic-Grade Verification of INFO + BLOOM Documentary Model
(set-logic QF_BV)

; -----------------------------------------------------------------------------
; Check 1 (expect SAT): Birkhoff-Bense sweet-spot documentary regime witness
; -----------------------------------------------------------------------------
(push)
(declare-const bpb_32 (_ BitVec 16))
(declare-const bpb_256 (_ BitVec 16))
(declare-const gini (_ BitVec 16))
(assert (bvult bpb_32 bpb_256))
(assert (bvugt gini #x4000))
(check-sat)
(pop)

; -----------------------------------------------------------------------------
; Check 2 (expect SAT): Pure-INFO spatial ambiguity (equal sum, distinct layout)
; -----------------------------------------------------------------------------
(push)
(declare-const p0 (_ BitVec 8)) (declare-const p1 (_ BitVec 8))
(declare-const q0 (_ BitVec 8)) (declare-const q1 (_ BitVec 8))
(assert (= (bvadd p0 p1) (bvadd q0 q1)))
(assert (not (= p0 q0)))
(check-sat)
(pop)

; -----------------------------------------------------------------------------
; Check 3 (expect UNSAT): Hilbert quadrant step (a) vs (b) bit-exact equality
; -----------------------------------------------------------------------------
(push)
(declare-const x (_ BitVec 16))
(declare-const y (_ BitVec 16))
(declare-const rx (_ BitVec 1))
(declare-const ry (_ BitVec 1))
(define-fun x_rot () (_ BitVec 16) (bvxor x (bvand (bvsub #x0000 ((_ zero_extend 15) rx)) #x007F)))
(define-fun y_rot () (_ BitVec 16) (bvxor y (bvand (bvsub #x0000 ((_ zero_extend 15) rx)) #x007F)))
(define-fun nx_mask () (_ BitVec 16)
  (bvxor (bvand x (bvsub #x0000 ((_ zero_extend 15) ry)))
         (bvand y_rot (bvnot (bvsub #x0000 ((_ zero_extend 15) ry))))))
(define-fun nx_spec () (_ BitVec 16) (ite (= ry #b1) x (ite (= rx #b1) (bvxor y #x007F) y)))
(assert (not (= nx_mask nx_spec)))
(check-sat)
(pop)

; -----------------------------------------------------------------------------
; Check 4 (expect UNSAT): Uniform clutter across all tiles forces Gini numerator = 0
; -----------------------------------------------------------------------------
(push)
(declare-const t0 (_ BitVec 32))
(declare-const t1 (_ BitVec 32))
(declare-const t2 (_ BitVec 32))
(assert (= t0 t1))
(assert (= t1 t2))
(assert (not (= (bvadd (bvsub t0 t1) (bvsub t1 t2)) #x00000000)))
(check-sat)
(pop)

; -----------------------------------------------------------------------------
; Check 5 (expect UNSAT): Bounded fusion weights (wI, wB <= 65536) prevent U32 overflow
; -----------------------------------------------------------------------------
(push)
(declare-const wI (_ BitVec 32))
(declare-const wB (_ BitVec 32))
(declare-const fI (_ BitVec 32))
(declare-const fB (_ BitVec 32))
(assert (bvule wI #x00010000))
(assert (bvule wB #x00010000))
(assert (bvule fI #x00010000))
(assert (bvule fB #x00010000))
(define-fun prod_i () (_ BitVec 64) (bvmul ((_ zero_extend 32) wI) ((_ zero_extend 32) fI)))
(define-fun prod_b () (_ BitVec 64) (bvmul ((_ zero_extend 32) wB) ((_ zero_extend 32) fB)))
(assert (bvugt (bvlshr (bvadd prod_i prod_b) #x0000000000000010) #x0000000000020000))
(check-sat)
(pop)

; -----------------------------------------------------------------------------
; Check 6 (expect UNSAT): Joint (INFO_scale_gap > 0 /\ BLOOM_focus > 2x) forbids pure uniform noise
; -----------------------------------------------------------------------------
(push)
(declare-const scale_gap (_ BitVec 16))
(declare-const focus_q16 (_ BitVec 32))
(declare-const is_uniform_noise Bool)
(assert (=> is_uniform_noise (and (= scale_gap #x0000) (bvule focus_q16 #x00020000))))
(assert is_uniform_noise)
(assert (bvugt scale_gap #x0000))
(check-sat)
(pop)

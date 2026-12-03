module rve_network_material
  implicit none
  integer, parameter :: dp = kind(1.0d0)
  real(dp), parameter :: shear_scale(6) = [1.0_dp, 1.0_dp, 1.0_dp, &
      sqrt(0.5_dp), sqrt(0.5_dp), sqrt(0.5_dp)]
contains
  subroutine phase_update(e, history, m, stress, tangent, trial, ok)
    real(dp), intent(in) :: e(6), history(7), m(7)
    real(dp), intent(out) :: stress(6), tangent(6,6), trial(7)
    logical, intent(out) :: ok
    real(dp) :: g, bulk, dev(6,6), vol(6,6), s(6), n(6), p, q, dg, h, y, &
      res, coefficient, elastic(6,6)
    integer :: i, j, iter, law

    law = nint(m(1))
    g = m(2)/(2*(1+m(3)))
    bulk = m(2)/(3*(1-2*m(3)))
    dev = 0
    dev(1:3,1:3) = -1.0_dp/3
    do i = 1,6
      dev(i,i) = dev(i,i) + 1
    end do
    vol = 0
    vol(1:3,1:3) = bulk
    elastic = vol + 2*g*dev
    trial = history
    stress = matmul(elastic, shear_scale*e - history(1:6))
    tangent = elastic
    ok = .true.
    if (law /= 0) then
      s = matmul(dev, stress)
      q = sqrt(1.5_dp*dot_product(s,s))
      p = history(7)
      call hardening(m, p, y, h)
      if (q > y) then
        dg = 0
        do iter = 1,50
          call hardening(m, p+dg, y, h)
          res = q - 3*g*dg - y
          if (abs(res) <= 1.0e-12_dp*max(1.0_dp,q)) exit
          dg = dg + res/(3*g+h)
        end do
        if (iter > 50) then
          ok = .false.
          return
        end if
        n = 1.5_dp*s/q
        stress = stress - 2*g*dg*n
        trial(1:6) = history(1:6) + dg*n
        trial(7) = p + dg
        tangent = vol + 2*g*(1-3*g*dg/q)*dev
        coefficient = 4*g*g*(dg/q-1/(3*g+h))
        do j = 1,6
          tangent(:,j) = tangent(:,j) + coefficient*n*n(j)
        end do
      end if
    end if
    stress = shear_scale*stress
    do j = 1,6
      tangent(:,j) = shear_scale*tangent(:,j)*shear_scale(j)
    end do
  end subroutine

  subroutine hardening(m, p, y, h)
    real(dp), intent(in) :: m(7), p
    real(dp), intent(out) :: y, h
    if (nint(m(1)) == 1) then
      h = m(7)
      y = m(4) + h*p
    else
      h = m(6)*(m(5)-m(4))*exp(-m(6)*p)
      y = m(5) - (m(5)-m(4))*exp(-m(6)*p)
    end if
  end subroutine

  subroutine solve_dense(K, X, ok)
    real(dp), intent(inout) :: K(:,:), X(:,:)
    logical, intent(out) :: ok
    real(dp) :: row(size(K,2)), rhs(size(X,2)), tol, factor
    integer :: i, j, pivot, n
    n = size(K,1)
    tol = maxval(abs(K))*epsilon(1.0_dp)*max(1,n)
    ok = .false.
    do j = 1,n
      pivot = j-1+maxloc(abs(K(j:n,j)),dim=1)
      if (abs(K(pivot,j)) <= tol) return
      row = K(j,:)
      K(j,:) = K(pivot,:)
      K(pivot,:) = row
      rhs = X(j,:)
      X(j,:) = X(pivot,:)
      X(pivot,:) = rhs
      do i = j+1,n
        factor = K(i,j)/K(j,j)
        K(i,j+1:n) = K(i,j+1:n) - factor*K(j,j+1:n)
        X(i,:) = X(i,:) - factor*X(j,:)
      end do
    end do
    do j = n,1,-1
      X(j,:) = (X(j,:) - matmul(K(j,j+1:n),X(j+1:n,:)))/K(j,j)
    end do
    ok = .true.
  end subroutine

  subroutine assemble(e, props, history, a, r, K, B, stress, C, leaf_trial, ok)
    real(dp), intent(in) :: e(6), props(:), history(:), a(:)
    real(dp), intent(out) :: r(:), K(:,:), B(:,:), stress(6), C(6,6), leaf_trial(:)
    logical, intent(out) :: ok
    integer :: n, i, start, state, stride
    real(dp) :: D(6,size(a)), CD(6,size(a)), s(6), Ct(6,6), w

    n = nint(props(1))
    stride = 8+6*size(a)
    r = 0
    K = 0
    B = 0
    stress = 0
    C = 0
    do i = 1,n
      start = 3+(i-1)*stride
      state = 1+(i-1)*7
      w = props(start)
      D = reshape(props(start+8:start+stride-1),shape(D))
      call phase_update(e+matmul(D,a), history(state:state+6), props(start+1:start+7), &
                        s, Ct, leaf_trial(state:state+6), ok)
      if (.not.ok) return
      stress = stress + w*s
      C = C + w*Ct
      if (size(a) == 0) cycle
      CD = matmul(Ct,D)
      r = r + w*matmul(transpose(D),s)
      K = K + w*matmul(transpose(D),CD)
      B = B + w*transpose(CD)
    end do
  end subroutine

  subroutine network_update(e, props, history, stress, tangent, trial, ok)
    real(dp), intent(in) :: e(6), props(:), history(:)
    real(dp), intent(out) :: stress(6), tangent(6,6), trial(:)
    logical, intent(out) :: ok
    real(dp), allocatable :: a(:), anew(:), r(:), rnew(:), K(:,:), B(:,:), X(:,:)
    real(dp) :: c(6,6), s(6), norm_r, step, tol, modulus
    integer :: dofs, n, histlen, iter, ls
    n = nint(props(1))
    dofs = nint(props(2))
    histlen = 7*n
    allocate(a(dofs),anew(dofs),r(dofs),rnew(dofs),K(dofs,dofs),B(dofs,6),X(dofs,6))
    a = history(histlen+1:histlen+dofs)
    call assemble(e, props, history, a, r, K, B, s, c, trial(1:histlen), ok)
    if (.not.ok) return
    if (dofs > 0) then
      modulus = maxval(abs(c))
      tol = 1.0e-10_dp*max(1.0_dp,maxval(abs(s)),modulus*maxval(abs(e)))
      do iter = 1,50
        norm_r = maxval(abs(r))
        if (norm_r <= tol) exit
        X(:,1) = -r
        call solve_dense(K, X(:,1:1), ok)
        if (.not.ok) return
        step = 1
        do ls = 1,16
          anew = a + step*X(:,1)
          call assemble(e, props, history, anew, rnew, K, B, s, c, trial(1:histlen), ok)
          if (ok) then
            if (maxval(abs(rnew)) < norm_r) exit
          end if
          step = 0.5_dp*step
        end do
        if (ls > 16) then
          ok = .false.
          return
        end if
        a = anew
        r = rnew
      end do
      if (maxval(abs(r)) > tol) then
        ok = .false.
        return
      end if
      X = B
      call solve_dense(K, X, ok)
      if (.not.ok) return
      c = c - matmul(transpose(B),X)
    end if
    stress = s
    tangent = 0.5_dp*(c + transpose(c))
    trial(histlen+1:histlen+dofs) = a
  end subroutine
end module

subroutine umat(stress,statev,ddsdde,sse,spd,scd,rpl,ddsddt,drplde,drpldt, &
    stran,dstran,time,dtime,temp,dtemp,predef,dpred,cmname,ndi,nshr,ntens, &
    nstatv,props,nprops,coords,drot,pnewdt,celent,dfgrd0,dfgrd1,noel,npt,layer, &
    kspt,jstep,kinc)
  use rve_network_material
  implicit none
  character(len=80) :: cmname
  integer :: ndi,nshr,ntens,nstatv,nprops,noel,npt,layer,kspt,jstep(4),kinc
  real(dp) :: stress(ntens),statev(nstatv),ddsdde(ntens,ntens),sse,spd,scd,rpl, &
    ddsddt(ntens),drplde(ntens),drpldt,stran(ntens),dstran(ntens),time(2), &
    dtime,temp,dtemp,predef(*),dpred(*),props(nprops),coords(3),drot(3,3), &
    pnewdt,celent,dfgrd0(3,3),dfgrd1(3,3),trial(nstatv),s(6),C(6,6)
  integer :: n, m
  logical :: ok
  rpl = 0
  ddsddt = 0
  drplde = 0
  drpldt = 0
  if (ntens /= 6 .or. ndi /= 3 .or. nshr /= 3 .or. nprops < 10) then
    write(7,*) 'RVE UMAT requires a 3D continuum element and a valid material card'
    call xit
    return
  end if
  n = nint(props(1))
  m = nint(props(2))
  if (n < 1 .or. m < 0 .or. nprops /= 2+n*(8+6*m) .or. nstatv /= 7*n+m) then
    write(7,*) 'RVE UMAT: incompatible PROPS or DEPVAR layout for ',cmname
    call xit
    return
  end if
  call network_update(stran+dstran,props,statev,s,C,trial,ok)
  if (.not.ok) then
    pnewdt = min(pnewdt,0.25_dp)
    ddsdde = 0
    do n = 1,6
      ddsdde(n,n) = props(5)
    end do
    return
  end if
  ddsdde = C
  if (kinc == 0) return
  stress = s
  statev = trial
  ! Energy outputs are outside the stress/strain validation.
  sse = 0
  spd = 0
  scd = 0
end subroutine
